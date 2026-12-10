"""Stage 0 (KQA Pro) — load the Wikidata-subset KB + normalize QA.

Downloads drt/kqa_pro (kb.json, train.json, val.json) and builds:
    data/kqapro/kg_graph.pkl    networkx.MultiDiGraph over ENTITIES (relations only;
                                bidirectional fwd/rev edges like load_metaqa)
    data/kqapro/name_index.pkl  lowercased entity name -> [entity_id]
    data/kqapro/kg_stats.json   node/edge/predicate/kind counts
    data/kqapro/qa/qa_{train,val}.jsonl   one record per question

KB schema (confirmed):
  concepts: {Qid: {name, instanceOf:[Qid]}}                      # type hierarchy
  entities: {Qid: {name, instanceOf:[concept Qid], attributes:[...], relations:[
                {predicate, object: entity Qid, direction: forward|backward, qualifiers}]}}
We keep the ENTITY-ENTITY relation graph (415k edges). Attributes (entity->literal)
and concepts are stored as node attributes (n_attr, kind=first instanceOf name), not
graph edges, so the graph is a clean entity topology comparable to MetaQA's.

QA: each item has question / answer (single string) / choices[10] / program (KoPL).
Topic entities = the inputs of `Find` ops in the program. Difficulty proxy =
program length (KQA Pro has no hop label).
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


def download_data(force: bool = False) -> None:
    from huggingface_hub import hf_hub_download
    config.kqapro_ensure_dirs()
    for f in ["kb.json", "train.json", "val.json"]:
        dest = config.KQAPRO_RAW_DIR / f
        if dest.exists() and not force:
            continue
        print(f"[load_kqapro] downloading {f}", file=sys.stderr)
        hf_hub_download(repo_id=config.KQAPRO_HF_REPO, filename=f, repo_type="dataset",
                        local_dir=str(config.KQAPRO_RAW_DIR))


def build_graph(kb: dict) -> nx.MultiDiGraph:
    """Entity-entity relation graph. Dedupe triples (KQA stores both directions),
    add fwd + rev edges so multi-hop traversal works (mirrors load_metaqa)."""
    concepts = kb["concepts"]
    entities = kb["entities"]

    def concept_name(cid: str) -> str:
        return concepts.get(cid, {}).get("name", cid)

    # canonical (subject, predicate, object) triples, deduped
    triples: set[tuple[str, str, str]] = set()
    for eid, e in entities.items():
        for rel in e.get("relations", []):
            o = rel.get("object")
            if o not in entities:            # entity-entity only
                continue
            p = rel.get("predicate", "")
            if rel.get("direction") == "backward":
                s, t = o, eid                # backward: predicate runs object -> e
            else:
                s, t = eid, o
            triples.add((s, p, t))

    g = nx.MultiDiGraph()
    for eid, e in entities.items():
        io = e.get("instanceOf", [])
        g.add_node(eid, name=e.get("name", eid),
                   kind=(concept_name(io[0]) if io else "entity"),
                   n_concepts=len(io), n_attr=len(e.get("attributes", [])))
    for s, p, t in triples:
        g.add_edge(s, t, kind=p, rev=False)
        g.add_edge(t, s, kind=p, rev=True)
    return g


def build_name_index(g: nx.MultiDiGraph) -> dict[str, list[str]]:
    idx: dict[str, list[str]] = defaultdict(list)
    for nid, attrs in g.nodes(data=True):
        name = (attrs.get("name") or "").strip().lower()
        if name:
            idx[name].append(nid)
    return dict(idx)


def compute_stats(g: nx.MultiDiGraph) -> dict:
    node_kinds = Counter(a.get("kind", "?") for _, a in g.nodes(data=True))
    fwd_pred = Counter(a["kind"] for _, _, a in g.edges(data=True) if not a.get("rev"))
    return {
        "n_nodes": g.number_of_nodes(),
        "n_directed_edges": g.number_of_edges(),
        "n_triples": int(sum(fwd_pred.values())),
        "n_predicates": len(fwd_pred),
        "node_kinds_top": dict(node_kinds.most_common(15)),
        "predicates_top": dict(fwd_pred.most_common(15)),
    }


_DATE_RE = re.compile(r"^\d{3,4}-\d{2}-\d{2}$")    # YYYY-MM-DD literals (KQA "when" answers)


def _answer_type(a: str) -> str:
    if a in ("yes", "no"):
        return "boolean"
    if _DATE_RE.match(a):                          # was wrongly falling through to "entity"
        return "date"
    if a.replace(".", "", 1).replace("-", "", 1).isdigit():
        return "number"
    return "entity"


def parse_qa(items: list[dict], split: str) -> list[dict]:
    out = []
    for i, q in enumerate(items):
        prog = q.get("program", [])
        topics = [inp for op in prog if op.get("function") == "Find" for inp in op.get("inputs", [])]
        ans = q.get("answer", "")
        out.append({
            "qid": f"{split}_{i}",
            "split": split,
            "question": q["question"],
            "answer": ans,
            "answers": [ans] if ans else [],        # list form for pipeline compat
            "answer_type": _answer_type(ans),
            "choices": q.get("choices", []),
            "topic_entities": topics,
            "n_steps": len(prog),
            "functions": [op.get("function") for op in prog],
        })
    return out


def write_qa(force: bool = False) -> dict[str, int]:
    counts = {}
    for split in config.KQAPRO_SPLITS:
        out = config.KQAPRO_QA_DIR / f"qa_{split}.jsonl"
        if out.exists() and not force:
            counts[split] = sum(1 for _ in open(out)); continue
        items = json.load(open(config.KQAPRO_RAW_DIR / f"{split}.json"))
        recs = parse_qa(items, split)
        with open(out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[split] = len(recs)
        print(f"[load_kqapro] wrote {out} ({len(recs)} questions)", file=sys.stderr)
    return counts


# ---- reload helpers (used by KQA align/features) ----
def load_graph() -> nx.MultiDiGraph:
    with open(config.KQAPRO_GRAPH_PATH, "rb") as f:
        return pickle.load(f)


def load_name_index() -> dict[str, list[str]]:
    with open(config.KQAPRO_NAME_INDEX_PATH, "rb") as f:
        return pickle.load(f)


def load_qa(split: str) -> list[dict]:
    p = config.KQAPRO_QA_DIR / f"qa_{split}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    config.kqapro_ensure_dirs()
    if not args.skip_download:
        download_data(force=args.force)

    if config.KQAPRO_GRAPH_PATH.exists() and not args.force:
        print(f"[load_kqapro] {config.KQAPRO_GRAPH_PATH} exists; --force to rebuild", file=sys.stderr)
        g = load_graph()
    else:
        print("[load_kqapro] loading kb.json...", file=sys.stderr)
        kb = json.load(open(config.KQAPRO_RAW_DIR / "kb.json"))
        g = build_graph(kb)
        with open(config.KQAPRO_GRAPH_PATH, "wb") as f:
            pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(config.KQAPRO_NAME_INDEX_PATH, "wb") as f:
            pickle.dump(build_name_index(g), f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = compute_stats(g)
    config.KQAPRO_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    qa_counts = write_qa(force=args.force)

    print("\n=== KQA Pro KG stats ===")
    print(json.dumps(stats, indent=2))
    print("\n=== QA split sizes ===")
    print(json.dumps(qa_counts, indent=2))
    print("\n=== sample questions (train) ===")
    for r in load_qa("train")[:4]:
        print(f"topic={r['topic_entities']} steps={r['n_steps']} "
              f"ans={r['answer']!r}({r['answer_type']}) q={r['question'][:70]!r}")


if __name__ == "__main__":
    main()
