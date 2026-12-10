"""Path-level DPD lessons for WebQSP.

The existing webqsp_lessons.py generates atomic relation lessons:
    head --relation--> answers

This script generates compositional path lessons:
    head --r1--> named middle --r2--> answers

The question is intentionally protocol-style rather than naturalized, so the
experiment tests path execution/composition instead of question paraphrasing.

  python src/webqsp_path_lessons.py --policy random --tag path2_ti2 \
      --topic-only --lessons-cap 2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import config
from webqsp_load import ncard_bucket


_REL_BLACKLIST = ("freebase.", "common.", "type.", "user.", "kg.", "dataworld.",
                  "base.descriptive_names.", "base.schemastaging.")


def _junk(rel: str) -> bool:
    return any(part.startswith(_REL_BLACKLIST) for part in rel.split("/"))


def seg(rel: str) -> str:
    return rel.split(".")[-1].replace("_", " ").strip()


def path_question(head_name: str, r1: str, r2: str) -> str:
    return f"starting from {head_name}, follow {seg(r1)}, then {seg(r2)}. what entities are reached"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="random",
                    help="base subset to append path lessons to")
    ap.add_argument("--lessons-cap", type=int, default=2,
                    help="max path lessons per source question")
    ap.add_argument("--ans-cap", type=int, default=8)
    ap.add_argument("--topic-only", action="store_true",
                    help="keep only paths whose head is a source topic entity")
    ap.add_argument("--tag", default="path2",
                    help="output suffix: <policy>_<tag>.jsonl")
    args = ap.parse_args()
    config.webqsp_ensure_dirs()

    mid2name = {}
    with open(config.WEBQSP_DATA_DIR / "mid2name.tsv", encoding="utf-8") as f:
        for line in f:
            mid, _, name = line.rstrip("\n").partition("\t")
            if name:
                mid2name[mid] = name
    ents = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "entities.txt", encoding="utf-8")]
    rels = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "relations.txt", encoding="utf-8")]
    gname = [mid2name.get(m) for m in ents]
    print(f"[wq-path2] {len(mid2name)} named mids", file=sys.stderr)

    facts = defaultdict(set)           # (h_gid, r1, r2) -> {t_gid}
    perq: list[tuple[str, list]] = []  # (qid, [(h_gid, r1, r2, topic_incident)])
    src = config.WEBQSP_DATA_DIR / "train_simple.json"
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            topic_g = set(r["entities"])
            tuples = r["subgraph"]["tuples"]

            def nm(g):
                return gname[g] if g < len(gname) else None

            out_by = defaultdict(list)
            for h, rr, t in tuples:
                if not _junk(rels[rr]):
                    out_by[h].append((rels[rr], t))

            cands = []
            for h, r1, m in [(h, rels[rr], t) for h, rr, t in tuples if not _junk(rels[rr])]:
                if args.topic_only and h not in topic_g:
                    continue
                if not (nm(h) and nm(m)):
                    continue
                for r2, t in out_by.get(m, []):
                    if not nm(t):
                        continue
                    facts[(h, r1, r2)].add(t)
                    cands.append((h, r1, r2, h in topic_g))
            perq.append((r["id"], cands))

    print(f"[wq-path2] global path keys: {len(facts)}", file=sys.stderr)

    lessons, seen = [], set()
    rel_hist = Counter()
    for qid, cands in perq:
        if args.topic_only:
            cands = [c for c in cands if c[3]]
        cands.sort(key=lambda c: (not c[3], c[1], c[2]))
        added = 0
        for hg, r1, r2, _ in cands:
            if added >= args.lessons_cap:
                break
            q = path_question(gname[hg], r1, r2)
            ql = q.lower()
            if ql in seen:
                continue
            answers = sorted(gname[t] for t in facts[(hg, r1, r2)] if gname[t])
            answers = [a for a in answers if a.lower() not in ql][:args.ans_cap]
            if not answers:
                continue
            seen.add(ql)
            lessons.append({"qid": f"{qid}#lesp2{len(lessons)}",
                            "hop": ncard_bucket(len(answers)),
                            "rel": f"{r1}/{r2}", "path_hops": 2,
                            "question": q, "answers": answers})
            rel_hist[f"{seg(r1)} -> {seg(r2)}"] += 1
            added += 1

    subset_path = config.WEBQSP_SELECTION_DIR / f"{args.policy}.jsonl"
    rows = [json.loads(l) for l in open(subset_path, encoding="utf-8") if l.strip()]
    out = config.WEBQSP_SELECTION_DIR / f"{args.policy}_{args.tag}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows + lessons:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_ans = [len(r["answers"]) for r in lessons]
    print(f"[wq-path2] wrote {out} ({len(rows)} base + {len(lessons)} path lessons)",
          file=sys.stderr)
    print(f"[wq-path2] answers/lesson mean {sum(n_ans)/max(1,len(n_ans)):.2f} | "
          f"top paths: {dict(rel_hist.most_common(10))}")
    print("=== samples ===")
    for r in lessons[:5]:
        print(f"- {r['question']}  ->  {r['answers'][:3]}{'...' if len(r['answers'])>3 else ''}")


if __name__ == "__main__":
    main()
