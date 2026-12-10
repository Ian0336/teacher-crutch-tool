"""Stage 2 — KG signals (features).

Three parts:
  1. precompute_node_metrics(g): global per-node topology, computed ONCE and
     cached to node_metrics.parquet  (degree, pagerank, clustering, core number,
     optional approximate betweenness).
  2. build_features(): per-example KG signal table from the aligned records +
     node metrics  ->  results/features.parquet.
  3. build_lqs_features(g): per-example SPECTRAL Local Quality Score (LQS), an
     independent signal track  ->  results/lqs_features.parquet.  Run via
     `python src/features.py --lqs`.  Kept separate from features.parquet / the
     composite score on purpose.

Per-example signals (question-level — we are scoring which *training question* to
keep):
  difficulty axis   : hop (gold), min_dist, max_dist
  reasoning structure: n_paths, subgraph_n_nodes, subgraph_n_triples
  branching         : n_answers, n_answers_reached
  topic centrality  : topic_deg / pagerank / clustering / core
  answer centrality : ans_deg_mean|max, ans_pagerank_mean
  linking quality   : ans_link_rate, n_topic_linked

Spectral LQS signals (part 3, separate table): for each question we seed a bounded
k-hop ego subgraph on the topic entity and compute Laplacian spectral attributes:
  lambda2 (Fiedler / algebraic connectivity), inv_kf (1 / Kirchhoff index),
  spectral_entropy.  These are percentile min-max normalized across the pool and
  combined as  LQS = a*lambda2_n + b*inv_kf_n + g*entropy_n  (a,b,g = 0.5,0.3,0.2).
  Lower LQS = a more bottlenecked / structurally fragile local subgraph.
"""
from __future__ import annotations

import argparse
import json
import sys

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from load_metaqa import load_graph

HUB_DEG = 1000   # skip exact clustering for hubs (≈0 anyway), keeps it tractable


# ---------------------------------------------------------------------------
# 1. Global per-node metrics (cached)
# ---------------------------------------------------------------------------
def precompute_node_metrics(g: nx.MultiDiGraph, heavy: bool = False) -> pd.DataFrame:
    print("[features] building simple undirected projection...", file=sys.stderr)
    U = nx.Graph(g)          # collapse direction + parallel edges
    # self-loops occur when a movie title collides with an attribute value
    # (e.g. a film literally named "Drama" with genre Drama); core/clustering reject them
    U.remove_edges_from(nx.selfloop_edges(U))
    DG = nx.DiGraph(g)       # simple directed (edges exist both ways from rev edges)

    print("[features] degree...", file=sys.stderr)
    deg = dict(U.degree())           # distinct neighbours
    print("[features] pagerank...", file=sys.stderr)
    pr = nx.pagerank(DG, alpha=0.85)
    print("[features] core number...", file=sys.stderr)
    core = nx.core_number(U)

    print("[features] clustering (hub-capped)...", file=sys.stderr)
    non_hub = [n for n in U.nodes if deg[n] <= HUB_DEG]
    clus = nx.clustering(U, nodes=non_hub)
    clustering = {n: clus.get(n, 0.0) for n in U.nodes}

    betweenness = None
    if heavy:
        k = min(500, U.number_of_nodes())
        print(f"[features] approx betweenness (k={k})...", file=sys.stderr)
        betweenness = nx.betweenness_centrality(U, k=k, seed=0, normalized=True)

    rows = []
    for n, attrs in g.nodes(data=True):
        row = {
            "node": n,
            "kind": attrs.get("kind", "?"),
            "deg": deg.get(n, 0),
            "deg_multi": g.degree(n),
            "pagerank": pr.get(n, 0.0),
            "clustering": clustering.get(n, 0.0),
            "core": core.get(n, 0),
        }
        if betweenness is not None:
            row["betweenness"] = betweenness.get(n, 0.0)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("node")
    return df


def load_node_metrics(force: bool = False, heavy: bool = False) -> pd.DataFrame:
    if config.NODE_METRICS_PATH.exists() and not force:
        return pd.read_parquet(config.NODE_METRICS_PATH)
    g = load_graph()
    df = precompute_node_metrics(g, heavy=heavy)
    df.to_parquet(config.NODE_METRICS_PATH)
    print(f"[features] wrote {config.NODE_METRICS_PATH} ({len(df)} nodes)", file=sys.stderr)
    return df


# ---------------------------------------------------------------------------
# 2. Per-example feature assembly
# ---------------------------------------------------------------------------
def _agg(metric: dict, nodes: list[str], how: str) -> float:
    vals = [metric[n] for n in nodes if n in metric]
    if not vals:
        return np.nan
    if how == "mean":
        return float(np.mean(vals))
    if how == "max":
        return float(np.max(vals))
    if how == "min":
        return float(np.min(vals))
    raise ValueError(how)


def build_features(node_metrics: pd.DataFrame) -> pd.DataFrame:
    deg = node_metrics["deg"].to_dict()
    pr = node_metrics["pagerank"].to_dict()
    clus = node_metrics["clustering"].to_dict()
    core = node_metrics["core"].to_dict()

    aligned_path = config.ALIGN_DIR / "aligned_train.jsonl"
    rows = []
    with open(aligned_path, encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            tnodes = a["topic_nodes"]
            anodes = a.get("answer_nodes", [])
            md = a["min_dist"]
            xd = a["max_dist"]
            rows.append({
                "qid": a["qid"],
                "hop": a["hop"],
                "topic_kind": (node_metrics["kind"].get(tnodes[0]) if tnodes else "?"),
                # difficulty axis
                "min_dist": md if md is not None else np.nan,
                "max_dist": xd if xd is not None else np.nan,
                # reasoning structure
                "n_paths": a["n_paths"],
                "subgraph_n_nodes": a["subgraph_n_nodes"],
                "subgraph_n_triples": a["subgraph_n_triples"],
                # branching
                "n_answers": a["n_answers"],
                "n_answers_reached": a["n_answers_reached"],
                # topic centrality
                "topic_deg": _agg(deg, tnodes, "mean"),
                "topic_pagerank": _agg(pr, tnodes, "mean"),
                "topic_clustering": _agg(clus, tnodes, "mean"),
                "topic_core": _agg(core, tnodes, "mean"),
                # answer centrality
                "ans_deg_mean": _agg(deg, anodes, "mean"),
                "ans_deg_max": _agg(deg, anodes, "max"),
                "ans_pagerank_mean": _agg(pr, anodes, "mean"),
                "ans_core_mean": _agg(core, anodes, "mean"),
                # linking quality
                "ans_link_rate": a["ans_link_rate"],
                "n_topic_linked": a["n_topic_linked"],
            })
    df = pd.DataFrame(rows)

    # log transforms for heavy-tailed counts (kept as extra columns)
    for c in ["n_paths", "subgraph_n_nodes", "subgraph_n_triples", "n_answers",
              "topic_deg", "ans_deg_mean", "ans_deg_max"]:
        df[f"log_{c}"] = np.log1p(df[c].astype(float))
    return df


# ---------------------------------------------------------------------------
# 3. Spectral LQS (independent track) — per-question local-subgraph quality
# ---------------------------------------------------------------------------
def bounded_ego_subgraph(
    g: nx.MultiDiGraph,
    seeds: list[str],
    *,
    k_hop: int,
    max_nodes: int,
    max_visits: int,
) -> nx.Graph | None:
    """Undirected BFS from `seeds` out to `k_hop`, capped at `max_nodes` (a
    guard against MetaQA hubs like Genre/Year). Returns the induced simple
    undirected subgraph (self-loops removed). The induced subgraph keeps ALL edges
    among visited nodes, so an early node-cap stop still yields a complete edge set."""
    seeds = [s for s in seeds if s in g]
    if not seeds:
        return None
    visited: set[str] = set(seeds)
    frontier = list(seeds)
    visits = 0
    for _ in range(k_hop):
        if not frontier or len(visited) >= max_nodes or visits >= max_visits:
            break
        nxt: list[str] = []
        for node in frontier:
            # MetaQA stores fwd+rev edges; union of succ|pred is direction-safe
            for nb in sorted(set(g.successors(node)) | set(g.predecessors(node))):
                visits += 1
                if nb not in visited:
                    visited.add(nb)
                    nxt.append(nb)
                    if len(visited) >= max_nodes:
                        break
            if len(visited) >= max_nodes or visits >= max_visits:
                break
        frontier = nxt
    U = nx.Graph(g.subgraph(visited))      # collapse direction + parallel edges
    U.remove_edges_from(nx.selfloop_edges(U))
    return U


def _empty_spectral() -> dict:
    return {"sg_n": 0, "sg_m": 0, "n_components": 0,
            "lambda2": np.nan, "inv_kf": np.nan, "spectral_entropy": np.nan}


def spectral_attributes(U: nx.Graph | None, eps: float = 1e-9) -> dict:
    """Laplacian spectral attributes of an undirected subgraph.
    L = D - A (unweighted); eigenvalues 0 = l1 <= l2 <= ... <= ln.
      lambda2          : Fiedler value / algebraic connectivity (0 if disconnected)
      inv_kf           : 1 / Kirchhoff index, Kf = n * sum_{i>=2} 1/li
                         (near-disconnected -> Kf = inf -> inv_kf = 0)
      spectral_entropy : normalized entropy of {li}_{i>=2}, H_raw / log(n-1)
    Subgraphs with < 3 nodes are degenerate -> spectral values NaN."""
    if U is None:
        return _empty_spectral()
    n = U.number_of_nodes()
    m = U.number_of_edges()
    if n < 3:
        return {"sg_n": n, "sg_m": m, "n_components": (1 if n else 0),
                "lambda2": np.nan, "inv_kf": np.nan, "spectral_entropy": np.nan}
    L = nx.laplacian_matrix(U, weight=None).toarray().astype(float)
    ev = np.linalg.eigvalsh(L)                 # ascending, symmetric PSD
    ev = np.clip(ev, 0.0, None)                # kill tiny negative fp noise
    tail = ev[1:]                              # l2 .. ln
    n_components = int(np.sum(ev < eps))       # multiplicity of 0 == #components
    lambda2 = float(ev[1])
    if np.any(tail < eps):                     # (near-)disconnected -> Kf = inf
        inv_kf = 0.0
    else:
        kf = n * float(np.sum(1.0 / tail))
        inv_kf = 1.0 / kf if kf > 0 else 0.0
    s = float(tail.sum())
    if s <= 0:
        spectral_entropy = 0.0
    else:
        p = tail / s
        p = p[p > 0]
        h_raw = float(-(p * np.log(p)).sum())
        spectral_entropy = h_raw / np.log(n - 1)
    return {"sg_n": n, "sg_m": m, "n_components": max(n_components, 1),
            "lambda2": lambda2, "inv_kf": inv_kf, "spectral_entropy": spectral_entropy}


def _percentile_minmax(s: pd.Series, lo_pct: float, hi_pct: float) -> pd.Series:
    """Percentile-based min-max to [0,1] with clipping. NaNs stay NaN;
    a degenerate (flat) signal maps to 0.5."""
    s = s.astype(float)
    valid = s.dropna()
    if valid.empty:
        return s
    lo = float(np.percentile(valid, lo_pct))
    hi = float(np.percentile(valid, hi_pct))
    if not np.isfinite(hi - lo) or hi <= lo:
        return s.where(s.isna(), 0.5)
    return ((s - lo) / (hi - lo)).clip(0.0, 1.0)


def build_lqs_features(
    g: nx.MultiDiGraph,
    *,
    k_hop: int,
    max_nodes: int,
    max_visits: int,
    weights: tuple[float, float, float],
    pctl: tuple[float, float],
    limit: int | None = None,
    aligned_path=None,
) -> pd.DataFrame:
    """Per-question spectral LQS table. One ego subgraph per question (seeded on the
    topic entity); raw spectral attributes, then cross-pool percentile min-max
    normalization and the weighted LQS combination. aligned_path defaults to MetaQA's
    aligned file; pass KQAPRO_ALIGN_PATH to build the KQA LQS table."""
    alpha, beta, gamma = weights
    aligned_path = aligned_path or (config.ALIGN_DIR / "aligned_train.jsonl")
    with open(aligned_path, encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]
    if limit:
        lines = lines[:limit]

    rows = []
    for line in tqdm(lines, desc="lqs", file=sys.stderr):
        try:
            a = json.loads(line)
        except json.JSONDecodeError:
            continue
        U = bounded_ego_subgraph(g, a["topic_nodes"], k_hop=k_hop,
                                 max_nodes=max_nodes, max_visits=max_visits)
        rows.append({"qid": a["qid"], "hop": a.get("hop", a.get("diff", 0)),
                     **spectral_attributes(U)})
    df = pd.DataFrame(rows)

    # cross-pool percentile min-max normalization, then weighted LQS
    df["lambda2_n"] = _percentile_minmax(df["lambda2"], *pctl)
    df["inv_kf_n"] = _percentile_minmax(df["inv_kf"], *pctl)
    df["entropy_n"] = _percentile_minmax(df["spectral_entropy"], *pctl)
    df["lqs"] = (alpha * df["lambda2_n"]
                 + beta * df["inv_kf_n"]
                 + gamma * df["entropy_n"])
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-metrics", action="store_true", help="recompute node metrics")
    ap.add_argument("--heavy", action="store_true", help="also compute approx betweenness")
    ap.add_argument("--lqs", action="store_true",
                    help="build the spectral LQS table (results/lqs_features.parquet); "
                         "independent track, does not touch features.parquet")
    ap.add_argument("--lqs-k-hop", type=int, default=config.LQS_K_HOP)
    ap.add_argument("--lqs-max-nodes", type=int, default=config.LQS_MAX_NODES)
    ap.add_argument("--lqs-limit", type=int, default=None,
                    help="only process the first N pooled questions (smoke test)")
    args = ap.parse_args()

    config.ensure_dirs()

    if args.lqs:
        g = load_graph()
        print(f"[lqs] graph={g.number_of_nodes()} nodes; k_hop={args.lqs_k_hop} "
              f"max_nodes={args.lqs_max_nodes} weights={config.LQS_WEIGHTS}",
              file=sys.stderr)
        df = build_lqs_features(
            g, k_hop=args.lqs_k_hop, max_nodes=args.lqs_max_nodes,
            max_visits=config.LQS_MAX_VISITS, weights=config.LQS_WEIGHTS,
            pctl=config.LQS_PCTL, limit=args.lqs_limit)
        df.to_parquet(config.LQS_FEATURES_PATH)
        n_ok = int(df["lqs"].notna().sum())
        print(f"[lqs] wrote {config.LQS_FEATURES_PATH} "
              f"({len(df)} rows, {n_ok} non-degenerate)", file=sys.stderr)
        print(f"\n=== LQS summary ({n_ok}/{len(df)} usable) ===")
        print(df[["sg_n", "sg_m", "n_components", "lambda2", "inv_kf",
                  "spectral_entropy", "lqs"]].describe().T.to_string())
        print("\n=== mean by hop ===")
        print(df.groupby("hop")[["sg_n", "lambda2", "inv_kf",
                                 "spectral_entropy", "lqs"]].mean().to_string())
        return

    node_metrics = load_node_metrics(force=args.force_metrics, heavy=args.heavy)
    print(f"[features] node metrics: {len(node_metrics)} nodes, "
          f"cols={list(node_metrics.columns)}", file=sys.stderr)

    df = build_features(node_metrics)
    df.to_parquet(config.FEATURES_PATH)
    print(f"[features] wrote {config.FEATURES_PATH} ({len(df)} rows, "
          f"{df.shape[1]} cols)", file=sys.stderr)

    print("\n=== feature table summary ===")
    print(df.describe(include="all").T.to_string())
    print("\n=== NaN counts ===")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
