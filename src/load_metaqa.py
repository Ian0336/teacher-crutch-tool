"""Stage 0 — Load MetaQA: build the WikiMovies KG + normalize QA splits.

Downloads the canonical vanilla MetaQA layout from the HuggingFace mirror
(camazlucas/MetaQA):
    kb/kb.txt                       subject|relation|object  (9 relations)
    {1,2,3}-hop/vanilla/qa_*.txt    question\tans1|ans2|...   (topic in [brackets])

Outputs (under data/metaqa/):
    raw/...                 the downloaded files, as-is
    kg_graph.pkl            networkx.MultiDiGraph (bidirectional edges)
    name_index.pkl          lowercased entity name -> [node]
    kg_stats.json           node/edge/relation counts, node-kind counts
    qa/qa_{train,dev,test}.jsonl   one record per question, all hops merged

Design notes:
  * KB "nodes" are entity-name strings (no separate IDs); node id == name.
  * Every relation head is a Movie. We traverse both directions (a forward and
    a reverse edge per triple) so multi-hop reasoning paths exist, mirroring the
    'both' handling. Each edge carries kind=<relation>, rev=bool.
  * 1-hop questions lowercase their topic entity, so linking is case-insensitive
    via the lowercased name index.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import Counter, defaultdict

import networkx as nx

import config

TOPIC_RE = re.compile(r"\[(.+?)\]")


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_data(force: bool = False) -> None:
    """Fetch kb.txt + the 9 qa files into RAW_DIR (preserving relative paths)."""
    from huggingface_hub import hf_hub_download

    config.ensure_dirs()
    files = [config.KB_FILE] + [
        config.qa_remote_path(h, s) for h in config.HOPS for s in config.SPLITS
    ]
    for rel in files:
        dest = config.RAW_DIR / rel
        if dest.exists() and not force:
            continue
        print(f"[load_metaqa] downloading {rel}", file=sys.stderr)
        hf_hub_download(
            repo_id=config.HF_REPO,
            filename=rel,
            repo_type="dataset",
            local_dir=str(config.RAW_DIR),
        )


# ---------------------------------------------------------------------------
# KG construction
# ---------------------------------------------------------------------------
def build_graph(kb_path) -> nx.MultiDiGraph:
    """Parse kb.txt into a MultiDiGraph with bidirectional edges + node kinds."""
    head_nodes: set[str] = set()
    tail_rel: dict[str, Counter] = defaultdict(Counter)
    triples: list[tuple[str, str, str]] = []

    skipped = 0
    with open(kb_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("|")
            if len(parts) != 3:
                skipped += 1
                continue
            s, r, o = parts
            triples.append((s, r, o))
            head_nodes.add(s)
            tail_rel[o][r] += 1
    if skipped:
        print(f"[load_metaqa] skipped {skipped} malformed KB lines", file=sys.stderr)

    g = nx.MultiDiGraph()

    def kind_of(node: str) -> str:
        if node in head_nodes:
            return "Movie"
        rel = tail_rel[node].most_common(1)[0][0] if tail_rel.get(node) else ""
        return config.RELATION_TO_TAIL_KIND.get(rel, "Entity")

    for s, r, o in triples:
        for n in (s, o):
            if n not in g:
                g.add_node(n, name=n, kind=kind_of(n))
        g.add_edge(s, o, kind=r, rev=False)   # forward: Movie -[r]-> attribute
        g.add_edge(o, s, kind=r, rev=True)    # reverse: enables multi-hop reasoning

    return g


def build_name_index(g: nx.MultiDiGraph) -> dict[str, list[str]]:
    """Lower-cased name -> [node] for case-insensitive entity linking."""
    idx: dict[str, list[str]] = defaultdict(list)
    for node in g.nodes:
        idx[node.strip().lower()].append(node)
    return dict(idx)


def compute_stats(g: nx.MultiDiGraph) -> dict:
    node_kinds = Counter(a.get("kind", "?") for _, a in g.nodes(data=True))
    # each undirected triple is stored as 2 directed edges; report forward only
    fwd_rel = Counter(a["kind"] for _, _, a in g.edges(data=True) if not a.get("rev"))
    return {
        "n_nodes": g.number_of_nodes(),
        "n_directed_edges": g.number_of_edges(),
        "n_triples": int(sum(fwd_rel.values())),
        "node_kinds": dict(node_kinds.most_common()),
        "relations": dict(fwd_rel.most_common()),
    }


# ---------------------------------------------------------------------------
# QA parsing
# ---------------------------------------------------------------------------
def parse_qa_file(path, hop: int, split: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                q_raw, ans_raw = line.split("\t", 1)
            except ValueError:
                continue
            m = TOPIC_RE.search(q_raw)
            topic = m.group(1).strip() if m else ""
            question = q_raw.replace("[", "").replace("]", "").strip()
            answers = [a.strip() for a in ans_raw.split("|") if a.strip()]
            records.append({
                "qid": f"{hop}hop_{split}_{i}",
                "split": split,
                "hop": hop,
                "question": question,
                "question_raw": q_raw,
                "topic_entity": topic,
                "answers": answers,
            })
    return records


def write_qa_splits() -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in config.SPLITS:
        all_recs = []
        for hop in config.HOPS:
            p = config.RAW_DIR / config.qa_remote_path(hop, split)
            all_recs.extend(parse_qa_file(p, hop, split))
        out = config.QA_DIR / f"qa_{split}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in all_recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[split] = len(all_recs)
        print(f"[load_metaqa] wrote {out} ({len(all_recs)} questions)", file=sys.stderr)
    return counts


# ---------------------------------------------------------------------------
# Reload helpers (used by downstream stages)
# ---------------------------------------------------------------------------
def load_graph() -> nx.MultiDiGraph:
    if not config.GRAPH_PATH.exists():
        raise FileNotFoundError(f"{config.GRAPH_PATH} missing — run load_metaqa.py first")
    with open(config.GRAPH_PATH, "rb") as f:
        return pickle.load(f)


def load_name_index() -> dict[str, list[str]]:
    if not config.NAME_INDEX_PATH.exists():
        raise FileNotFoundError(f"{config.NAME_INDEX_PATH} missing — run load_metaqa.py first")
    with open(config.NAME_INDEX_PATH, "rb") as f:
        return pickle.load(f)


def load_qa(split: str) -> list[dict]:
    p = config.QA_DIR / f"qa_{split}.jsonl"
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    config.ensure_dirs()
    if not args.skip_download:
        download_data(force=args.force)

    if config.GRAPH_PATH.exists() and not args.force:
        print(f"[load_metaqa] {config.GRAPH_PATH} exists; --force to rebuild", file=sys.stderr)
        g = load_graph()
    else:
        kb_path = config.RAW_DIR / config.KB_FILE
        print("[load_metaqa] building graph...", file=sys.stderr)
        g = build_graph(kb_path)
        name_idx = build_name_index(g)
        with open(config.GRAPH_PATH, "wb") as f:
            pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(config.NAME_INDEX_PATH, "wb") as f:
            pickle.dump(name_idx, f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = compute_stats(g)
    config.KG_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    qa_counts = write_qa_splits()

    print("\n=== MetaQA KG stats ===")
    print(json.dumps(stats, indent=2))
    print("\n=== QA split sizes ===")
    print(json.dumps(qa_counts, indent=2))

    # show 3 sample questions per hop from the train split
    print("\n=== sample questions (train) ===")
    by_hop: dict[int, list[dict]] = defaultdict(list)
    for r in load_qa("train"):
        if len(by_hop[r["hop"]]) < 3:
            by_hop[r["hop"]].append(r)
    for hop in config.HOPS:
        for r in by_hop[hop]:
            print(f"[{hop}-hop] topic={r['topic_entity']!r} q={r['question']!r} "
                  f"ans={r['answers'][:4]}{'...' if len(r['answers']) > 4 else ''}")


if __name__ == "__main__":
    main()
