"""Multi-strategy graph expansion from RRF seeds.

After hybrid retrieval produces a set of seed chunks, we walk the knowledge
graph to discover related chunks that pure lexical/semantic retrieval missed.

Two strategies running in parallel
-----------------------------------

**Strategy A — Structural chunk neighbors (1-hop, high precision)**
    ``seed_chunk -- ANSWERS|CONTAINS_CODE --> related_chunk``

    Chunks in the same Q&A pair. By construction, structurally related
    chunks are tightly relevant to the seed. ``hop_penalty = 0.6``.

**Strategy B — Entity hub walk (2-hop, GraphRAG payoff)**
    ``seed_chunk -- MENTIONS --> entity -- MENTIONED_BY --> other_chunk``

    The "find chunks via shared entities" pattern. This is what fills
    semantic gaps — chunks about ``pandas.concat`` reachable from chunks
    about ``pandas.merge`` via a shared ``pandas`` entity. ``hop_penalty = 0.3``.

The MENTIONED_BY direction requires a reverse-MENTIONS index because our
stored graph keeps only the forward direction (saves disk, costs memory at
load time). The caller passes the precomputed reverse index as
``entity_to_chunks``.

Hub filter
----------
Some entities are too connected to be useful (``numpy`` touches ~7K chunks).
Walking through them surfaces noise. We skip entities whose chunk-list
exceeds ``HUB_MAX_DEGREE = 500``.
"""

from __future__ import annotations

import math

__all__ = [
    "graph_expand",
    "EXPAND_TOTAL_MAX", "HUB_MAX_DEGREE",
    "STRUCT_PER_SEED", "MENTIONS_PER_SEED",
]


EXPAND_TOTAL_MAX = 20    # max expansion chunks added to the candidate pool
HUB_MAX_DEGREE = 500     # skip entities with > 500 chunk mentions (noise hubs)
STRUCT_PER_SEED = 2      # max structural expansions per seed
MENTIONS_PER_SEED = 2    # max entity-hub expansions per seed


def graph_expand(
    seeds: list[dict],
    adj: dict[str, dict[str, dict]],
    entity_to_chunks: dict[str, list[tuple[int, float]]],
    *,
    total_max: int = EXPAND_TOTAL_MAX,
    hub_max_degree: int = HUB_MAX_DEGREE,
    struct_per_seed: int = STRUCT_PER_SEED,
    mentions_per_seed: int = MENTIONS_PER_SEED,
) -> list[dict]:
    """Multi-strategy graph expansion from RRF seeds.

    Parameters
    ----------
    seeds : list of dicts
        Output of :func:`graphrag.query.rrf.hybrid_search_rrf`. Each dict
        must contain ``chunk_id`` and ``rrf_score``.
    adj : dict[node_id, dict[node_id, edge_data]]
        The graph's forward adjacency dict, produced by
        :func:`graphrag.graph.builder.build_graph`. Each edge_data dict has
        ``type`` and ``weight``.
    entity_to_chunks : dict[entity_node_id, list[(chunk_id, weight)]]
        Reverse MENTIONS index, built at load time by walking ``adj`` once.
    total_max, hub_max_degree, struct_per_seed, mentions_per_seed : int
        Tunables. See module-level constants for defaults.

    Returns
    -------
    list of dicts with keys:
        ``chunk_id``         — discovered chunk
        ``expansion_score``  — scaled by hop penalty + edge quality
        ``via_seed``         — chunk_id of the seed this came from
        ``via_path``         — human-readable hop description

    Sorted by ``expansion_score`` descending. Length ≤ ``total_max``.
    """
    seed_ids = {s["chunk_id"] for s in seeds}
    expanded: dict[int, dict] = {}

    def add_or_improve(cid: int, score: float, via_seed: int, via_path: str) -> bool:
        """Insert/upgrade an expansion entry. Returns True if changed."""
        if cid in seed_ids:
            return False
        prev = expanded.get(cid)
        if prev is None or score > prev["expansion_score"]:
            expanded[cid] = {
                "chunk_id": cid,
                "expansion_score": score,
                "via_seed": via_seed,
                "via_path": via_path,
            }
            return True
        return False

    for seed in seeds:
        seed_cid = seed["chunk_id"]
        seed_rrf = seed["rrf_score"]
        seed_node = f"chunk:{seed_cid}"
        seed_neighbors = adj.get(seed_node, {})
        if not seed_neighbors:
            continue

        # --- Strategy A: structural neighbors (ANSWERS, CONTAINS_CODE) ---
        struct_added = 0
        for nbr_id, edge_data in seed_neighbors.items():
            if struct_added >= struct_per_seed:
                break
            if (edge_data["type"] in ("ANSWERS", "CONTAINS_CODE")
                    and nbr_id.startswith("chunk:")):
                new_cid = int(nbr_id.split(":")[1])
                score = seed_rrf * 0.6
                path = f"chunk:{seed_cid} --{edge_data['type']}--> chunk:{new_cid}"
                if add_or_improve(new_cid, score, seed_cid, path):
                    struct_added += 1

        # --- Strategy B: entity hub walk (MENTIONS → reverse-MENTIONS) ---
        mentions_added = 0
        entities_mentioned = [
            (nbr_id, ed["weight"])
            for nbr_id, ed in seed_neighbors.items()
            if ed["type"] == "MENTIONS" and nbr_id.startswith("entity:")
        ]
        # Walk through the strongest mentions first
        entities_mentioned.sort(key=lambda x: x[1], reverse=True)

        for entity_node, _mention_weight in entities_mentioned:
            if mentions_added >= mentions_per_seed:
                break
            other_chunks = entity_to_chunks.get(entity_node, [])
            # Hub filter: skip overly common entities
            if len(other_chunks) > hub_max_degree:
                continue
            other_chunks_sorted = sorted(other_chunks, key=lambda x: x[1], reverse=True)
            for ocid, ow in other_chunks_sorted[:3]:
                if mentions_added >= mentions_per_seed:
                    break
                if ocid == seed_cid or ocid in seed_ids:
                    continue
                # 2-hop penalty + log-scale edge weight normalization
                edge_quality = min(1.0, math.log1p(ow) / 5.0)
                score = seed_rrf * 0.3 * edge_quality
                path = (f"chunk:{seed_cid} --MENTIONS--> {entity_node}"
                        f" --MENTIONED_BY--> chunk:{ocid}")
                if add_or_improve(ocid, score, seed_cid, path):
                    mentions_added += 1

        if len(expanded) >= total_max:
            break

    return sorted(
        expanded.values(),
        key=lambda d: d["expansion_score"],
        reverse=True,
    )[:total_max]


def build_reverse_mentions_index(
    adj: dict[str, dict[str, dict]],
) -> dict[str, list[tuple[int, float]]]:
    """Walk the forward adjacency dict to build a reverse MENTIONS index.

    Our stored graph only has forward edges (chunk → entity). For entity-hub
    expansion we need the reverse (entity → list of chunks). We build it in
    memory at load time — takes <1 second for the V2 graph and uses ~50 MB.

    Returns
    -------
    dict[entity_node_id, list[(chunk_id, mention_weight)]]
    """
    reverse: dict[str, list[tuple[int, float]]] = {}
    for src_id, neighbors in adj.items():
        if not src_id.startswith("chunk:"):
            continue
        chunk_id = int(src_id.split(":")[1])
        for nbr_id, edge_data in neighbors.items():
            if edge_data["type"] != "MENTIONS":
                continue
            if not nbr_id.startswith("entity:"):
                continue
            weight = float(edge_data["weight"])
            reverse.setdefault(nbr_id, []).append((chunk_id, weight))
    return reverse
