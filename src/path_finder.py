"""Bounded BFS path utilities over a networkx MultiDiGraph.

Bounded breadth-first path search:
  * decoupled from any specific loader (operates on any MultiDiGraph),
  * adds a visit budget so high-degree nodes (popular movies, year nodes with
    thousands of films) can't blow up 3-hop enumeration at 300k-question scale,
  * records edge `kind` + `rev` on each triple for later verbalization,
  * adds a bounded multi-target shortest-distance helper.

A Triple is (head, kind, rev, tail); a Path is a list of Triples.
"""
from __future__ import annotations

from collections import deque

import networkx as nx

Triple = tuple[str, str, bool, str]
Path = list[Triple]


def bounded_distances(
    g: nx.MultiDiGraph,
    src: str,
    targets: set[str],
    *,
    max_hops: int,
    max_visits: int = 20000,
) -> dict[str, int]:
    """Forward BFS from src; return {target: distance} for targets reached within
    max_hops. Stops early once all targets found or the visit budget is hit."""
    if src not in g:
        return {}
    found: dict[str, int] = {}
    remaining = set(targets)
    if src in remaining:
        found[src] = 0
        remaining.discard(src)
    seen = {src}
    q: deque[tuple[str, int]] = deque([(src, 0)])
    visits = 0
    while q and remaining and visits < max_visits:
        node, dist = q.popleft()
        visits += 1
        if dist >= max_hops:
            continue
        for _, nbr in g.out_edges(node):
            if nbr in seen:
                continue
            seen.add(nbr)
            if nbr in remaining:
                found[nbr] = dist + 1
                remaining.discard(nbr)
            q.append((nbr, dist + 1))
    return found


def find_paths(
    g: nx.MultiDiGraph,
    src: str,
    tgt: str,
    *,
    max_hops: int = 3,
    max_paths: int = 10,
    max_visits: int = 20000,
) -> list[Path]:
    """BFS up to max_hops from src; collect simple paths to tgt (bounded)."""
    if src == tgt or src not in g or tgt not in g:
        return []
    paths: list[Path] = []
    # queue items: (node, visited_nodes, triples_so_far)
    q: deque[tuple[str, list[str], Path]] = deque([(src, [src], [])])
    visits = 0
    while q and len(paths) < max_paths and visits < max_visits:
        node, visited, triples = q.popleft()
        visits += 1
        if len(triples) >= max_hops:
            continue
        for _, nbr, attrs in g.out_edges(node, data=True):
            if nbr in visited:
                continue
            tr: Triple = (node, attrs.get("kind", ""), bool(attrs.get("rev", False)), nbr)
            new_triples = triples + [tr]
            if nbr == tgt:
                paths.append(new_triples)
                if len(paths) >= max_paths:
                    break
            else:
                q.append((nbr, visited + [nbr], new_triples))
    return paths


def find_paths_between_sets(
    g: nx.MultiDiGraph,
    src_nodes: list[str],
    tgt_nodes: list[str],
    *,
    max_hops: int = 3,
    max_paths_per_pair: int = 5,
    max_visits: int = 20000,
) -> list[Path]:
    """All pairwise paths between two node sets, deduplicated."""
    seen: set[tuple] = set()
    out: list[Path] = []
    for s in src_nodes:
        for t in tgt_nodes:
            if s == t:
                continue
            for p in find_paths(g, s, t, max_hops=max_hops,
                                max_paths=max_paths_per_pair, max_visits=max_visits):
                key = tuple(p)
                if key not in seen:
                    seen.add(key)
                    out.append(p)
    return out


def subgraph_nodes(paths: list[Path]) -> set[str]:
    nodes: set[str] = set()
    for p in paths:
        for h, _, _, t in p:
            nodes.add(h)
            nodes.add(t)
    return nodes


def paths_to_triples(paths: list[Path]) -> list[Triple]:
    seen: set[Triple] = set()
    out: list[Triple] = []
    for p in paths:
        for tr in p:
            if tr not in seen:
                seen.add(tr)
                out.append(tr)
    return out
