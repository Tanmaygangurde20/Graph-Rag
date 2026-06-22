"""Knowledge graph builder.

Builds an in-memory graph from a chunks DataFrame. The graph is a pair of
plain Python dictionaries:

``nodes : dict[str, dict]``
    ``node_id`` → ``{"type": "chunk"|"entity", "data": {...}}``

``adj : dict[str, dict[str, dict]]``
    ``src_id`` → ``dst_id`` → ``{"type": edge_type, "weight": float}``

Node IDs are strings: ``"chunk:42"``, ``"entity:pandas"``,
``"entity:exc:ValueError"``.

Edge types
----------
``MENTIONS``        chunk → entity         weight = entity TF in chunk
``ANSWERS``         answer_chunk → q_chunk weight = 1.0
``CONTAINS_CODE``   parent_chunk → code_chunk  weight = 1.0
``CO_OCCURS_WITH``  entity ↔ entity         weight = co-occurrence count

CO_OCCURS_WITH is undirected but stored as two directed edges for fast
``adj[src][dst]`` lookup in either direction.

Entity threshold
----------------
``MIN_ENTITY_FREQ = 3`` — entities mentioned in fewer than 3 chunks become
singletons that add no graph connectivity. We filter them out.

Why not NetworkX?
-----------------
The graph supports exactly two query-time operations: one-hop lookup from a
known source, and edge-type filtering. A plain dict-of-dicts does both with
no overhead. NetworkX would carry many algorithms we never call, take longer
to load via pickle, and use more memory.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        """Fallback when tqdm isn't installed — return the iterable unchanged."""
        return iterable

from graphrag.graph.entity_extraction import extract_entities

__all__ = ["build_graph", "MIN_ENTITY_FREQ", "CO_MIN"]


MIN_ENTITY_FREQ = 3  # entity must appear in ≥ this many chunks to become a node
CO_MIN = 2           # entity pair must co-occur in ≥ this many chunks to keep edge


def build_graph(
    chunks_df: pd.DataFrame,
    variant_name: str,
) -> tuple[dict[str, dict], dict[str, dict[str, dict]], dict[str, Any]]:
    """Build the full graph for one chunk variant.

    Parameters
    ----------
    chunks_df : pd.DataFrame
        Output of one chunking variant. Must contain columns:
        ``chunk_id, doc_type, parent_qid, parent_aid, score, is_accepted,
        text, char_len``.
    variant_name : str
        Used in progress prints and saved in ``stats["variant"]``. Pass
        ``"v1_fixed"``, ``"v2_sentence"``, or ``"v3_semantic"``.

        Note: structural edges (ANSWERS, CONTAINS_CODE) require doc_type
        distinctions. They are skipped for ``"v1_fixed"`` since that variant
        emits every chunk as ``doc_type="mixed"``.

    Returns
    -------
    nodes : dict
    adj : dict
    stats : dict
        Counts of nodes, edges by type, entities seen vs kept, etc.
    """
    nodes: dict[str, dict] = {}
    adj: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))

    # === Pass 1: extract entities + count global frequency ===
    print(f"\n[{variant_name}] Pass 1: extracting entities from {len(chunks_df):,} chunks...")
    chunk_entities: dict[int, Counter[str]] = {}
    entity_freq: Counter[str] = Counter()

    for _, row in tqdm(chunks_df.iterrows(), total=len(chunks_df),
                       desc=f"{variant_name} extract"):
        ents = extract_entities(row["text"], row["doc_type"])
        cid = int(row["chunk_id"])
        chunk_entities[cid] = ents
        for ent in ents:
            entity_freq[ent] += 1

    # === Pass 2: which entities become nodes? Apply MIN_ENTITY_FREQ threshold ===
    kept_entities = {ent for ent, freq in entity_freq.items()
                     if freq >= MIN_ENTITY_FREQ}
    print(f"[{variant_name}] Entities ≥ {MIN_ENTITY_FREQ} chunks: "
          f"{len(kept_entities):,} / {len(entity_freq):,} unique")

    # === Pass 3: create chunk nodes ===
    print(f"[{variant_name}] Pass 3: creating chunk nodes...")
    for _, row in chunks_df.iterrows():
        nid = f"chunk:{int(row['chunk_id'])}"
        nodes[nid] = {
            "type": "chunk",
            "data": {
                "doc_type": row["doc_type"],
                "parent_qid": int(row["parent_qid"]),
                "parent_aid": int(row["parent_aid"]),
                "score": int(row["score"]),
                "is_accepted": bool(row["is_accepted"]),
                "char_len": int(row["char_len"]),
            },
        }

    # === Pass 4: create entity nodes ===
    print(f"[{variant_name}] Pass 4: creating entity nodes...")
    for ent in kept_entities:
        nid = f"entity:{ent}"
        nodes[nid] = {
            "type": "entity",
            "data": {
                "name": ent,
                "mention_count": int(entity_freq[ent]),
            },
        }

    # === Pass 5: MENTIONS edges + co-occurrence counting ===
    print(f"[{variant_name}] Pass 5: building MENTIONS edges...")
    co_occur_counts: Counter[tuple[str, str]] = Counter()

    for cid, ents in tqdm(chunk_entities.items(), desc=f"{variant_name} edges"):
        chunk_node = f"chunk:{cid}"
        kept = {e: tf for e, tf in ents.items() if e in kept_entities}
        for ent, tf in kept.items():
            ent_node = f"entity:{ent}"
            adj[chunk_node][ent_node] = {"type": "MENTIONS", "weight": float(tf)}
        # Track co-occurrence within this chunk
        kept_list = sorted(kept.keys())
        for i in range(len(kept_list)):
            for j in range(i + 1, len(kept_list)):
                co_occur_counts[(kept_list[i], kept_list[j])] += 1

    # === Pass 6: CO_OCCURS_WITH edges (undirected, stored bidirectionally) ===
    print(f"[{variant_name}] Pass 6: building CO_OCCURS_WITH edges "
          f"({len(co_occur_counts):,} pairs)...")
    co_kept = 0
    for (a, b), cnt in co_occur_counts.items():
        if cnt < CO_MIN:
            continue
        an, bn = f"entity:{a}", f"entity:{b}"
        adj[an][bn] = {"type": "CO_OCCURS_WITH", "weight": float(cnt)}
        adj[bn][an] = {"type": "CO_OCCURS_WITH", "weight": float(cnt)}
        co_kept += 1

    # === Pass 7: structural edges (ANSWERS, CONTAINS_CODE) ===
    # These come from chunk metadata, not from extraction. Only meaningful for
    # variants that distinguish doc_types (V2, V3). V1 emits everything as
    # "mixed" so the structural information is unavailable.
    print(f"[{variant_name}] Pass 7: building structural edges...")
    ans_count = 0
    code_count = 0

    if variant_name != "v1_fixed":
        # Index chunks by parent question for fast lookup
        by_qid: dict[int, dict[str, list]] = defaultdict(
            lambda: {"question": [], "answer_prose": [], "code_q": [], "code_a": []}
        )
        for _, row in chunks_df.iterrows():
            qid = int(row["parent_qid"])
            cid = int(row["chunk_id"])
            dt = row["doc_type"]
            aid = int(row["parent_aid"])
            if dt == "question":
                by_qid[qid]["question"].append(cid)
            elif dt == "answer_prose":
                by_qid[qid]["answer_prose"].append((cid, aid))
            elif dt == "code":
                if aid == -1:  # code originated in the question body
                    by_qid[qid]["code_q"].append(cid)
                else:
                    by_qid[qid]["code_a"].append((cid, aid))

        for qid, slots in by_qid.items():
            q_cids = slots["question"]
            # ANSWERS: answer_prose chunks → question chunks
            for (a_cid, _aid) in slots["answer_prose"]:
                for q_cid in q_cids:
                    adj[f"chunk:{a_cid}"][f"chunk:{q_cid}"] = {
                        "type": "ANSWERS", "weight": 1.0,
                    }
                    ans_count += 1
            # CONTAINS_CODE: question chunks → code chunks from the same question
            for q_cid in q_cids:
                for c_cid in slots["code_q"]:
                    adj[f"chunk:{q_cid}"][f"chunk:{c_cid}"] = {
                        "type": "CONTAINS_CODE", "weight": 1.0,
                    }
                    code_count += 1
            # CONTAINS_CODE: answer_prose → code chunks from the SAME answer
            ans_by_aid: dict[int, list[int]] = defaultdict(list)
            for (a_cid, aid) in slots["answer_prose"]:
                ans_by_aid[aid].append(a_cid)
            code_by_aid: dict[int, list[int]] = defaultdict(list)
            for (c_cid, aid) in slots["code_a"]:
                code_by_aid[aid].append(c_cid)
            for aid, a_cids in ans_by_aid.items():
                for c_cid in code_by_aid.get(aid, []):
                    for a_cid in a_cids:
                        adj[f"chunk:{a_cid}"][f"chunk:{c_cid}"] = {
                            "type": "CONTAINS_CODE", "weight": 1.0,
                        }
                        code_count += 1

    # Convert defaultdicts → plain dicts for pickling
    adj_plain: dict[str, dict[str, dict]] = {k: dict(v) for k, v in adj.items()}

    stats: dict[str, Any] = {
        "variant": variant_name,
        "n_nodes_total": len(nodes),
        "n_nodes_chunk": sum(1 for n in nodes.values() if n["type"] == "chunk"),
        "n_nodes_entity": sum(1 for n in nodes.values() if n["type"] == "entity"),
        "n_edges_mentions": sum(
            1 for dsts in adj_plain.values() for d in dsts.values()
            if d["type"] == "MENTIONS"
        ),
        "n_edges_co_occurs": co_kept * 2,  # stored as two directed
        "n_edges_answers": ans_count,
        "n_edges_contains_code": code_count,
        "n_entities_seen": len(entity_freq),
        "n_entities_kept": len(kept_entities),
    }
    stats["n_edges_total"] = (
        stats["n_edges_mentions"]
        + stats["n_edges_co_occurs"]
        + stats["n_edges_answers"]
        + stats["n_edges_contains_code"]
    )

    return nodes, adj_plain, stats
