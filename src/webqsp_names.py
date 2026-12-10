"""Build mid2name for WebQSP from the dataset's OWN answer annotations.

Every answer carries {kb_id, text}; aggregating over TRAIN+DEV gives a
~30k-entity name map with ZERO external dependencies and no test leakage
(test_simple.json is deliberately excluded). With correct global-id indexing
this names a median of ~200 both-endpoint edges per train subgraph — far more
than the 8 lessons/question cap needs.

(History: the Freebase-Easy freebase-links.txt route was tried and DISCARDED —
its name↔URI pairing disagrees with the dataset's own ground truth on 98.1%
of overlapping MIDs, i.e. the dump is internally misaligned.)

  python src/webqsp_names.py
  -> data/webqsp/mid2name.tsv + coverage/feasibility report
"""
from __future__ import annotations

import argparse
import json
import sys

import config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev"],
                    help="answer-annotation splits to harvest (default train+dev; "
                         "pass just 'train' for the train-only leakage-ablation map)")
    ap.add_argument("--out", default="mid2name.tsv",
                    help="output filename under WEBQSP_DATA_DIR")
    args = ap.parse_args()
    if "test" in args.splits:
        raise SystemExit("refusing to harvest names from test (leakage)")

    config.webqsp_ensure_dirs()
    mid2name: dict[str, str] = {}
    for split in args.splits:
        src = config.WEBQSP_DATA_DIR / f"{split}_simple.json"
        with open(src, encoding="utf-8") as f:
            for line in f:
                for a in json.loads(line)["answers"]:
                    if a.get("text") and a["kb_id"] not in mid2name:
                        mid2name[a["kb_id"]] = a["text"]

    out = config.WEBQSP_DATA_DIR / args.out
    with open(out, "w", encoding="utf-8") as f:
        for mid, name in mid2name.items():
            f.write(f"{mid}\t{name}\n")
    print(f"[names] wrote {len(mid2name)} {'+'.join(args.splits)} answer names -> {out}", file=sys.stderr)

    # feasibility: both-endpoint-named edges per train question (GLOBAL tuple ids)
    ents = [l.strip() for l in open(config.WEBQSP_DATA_DIR / "entities.txt", encoding="utf-8")]
    named = {i for i, m in enumerate(ents) if m in mid2name}
    per_q, topics, n = [], 0, 0
    with open(config.WEBQSP_DATA_DIR / "train_simple.json", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            per_q.append(sum(1 for h, _, t in r["subgraph"]["tuples"]
                             if h in named and t in named))
            topics += any(e in named for e in r["entities"])
            if n >= 500:
                break
    per_q.sort()
    print(f"[names] (500 train Qs) both-endpoint-named edges/question: "
          f"median {per_q[len(per_q)//2]}, p25 {per_q[len(per_q)//4]}, "
          f"p75 {per_q[3*len(per_q)//4]} | topics named {topics}/500", file=sys.stderr)


if __name__ == "__main__":
    main()
