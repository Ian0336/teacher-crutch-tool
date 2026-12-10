"""Stage 0 (WebQSP) — normalize the NSM/GraftNet-preprocessed splits.

Reads data/webqsp/{train,dev,test}_simple.json (one JSON per line:
{id, question, entities, answers:[{kb_id,text}], subgraph}) and writes slim
qa_{split}.jsonl records: {qid, split, question, answers:[surface texts],
n_answers, n_null_answers, ncard}. Questions with ZERO named answers are
dropped (Freebase CVT/date answers without text). The heavy subgraph stays in
the raw files (only needed later for lessons).

  python src/webqsp_load.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import config


def ncard_bucket(n: int) -> str:
    for lo, hi, lab in config.WEBQSP_NCARD_BUCKETS:
        if lo <= n <= hi:
            return lab
    return config.WEBQSP_NCARD_BUCKETS[-1][2]


def parse_split(split: str) -> tuple[list[dict], int]:
    src = config.WEBQSP_DATA_DIR / f"{split}_simple.json"
    out, dropped = [], 0
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            texts = [a["text"] for a in r["answers"] if a.get("text")]
            if not texts:
                dropped += 1
                continue
            out.append({"qid": r["id"], "split": split, "question": r["question"],
                        "answers": texts, "n_answers": len(texts),
                        "n_null_answers": len(r["answers"]) - len(texts),
                        "ncard": ncard_bucket(len(texts))})
    return out, dropped


def load_qa(split: str) -> list[dict]:
    p = config.WEBQSP_QA_DIR / f"qa_{split}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main() -> None:
    config.webqsp_ensure_dirs()
    for split in config.WEBQSP_SPLITS:
        recs, dropped = parse_split(split)
        out = config.WEBQSP_QA_DIR / f"qa_{split}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        card = Counter(r["ncard"] for r in recs)
        mean_na = sum(r["n_answers"] for r in recs) / len(recs)
        print(f"[webqsp] {split}: kept {len(recs)} (dropped {dropped} no-named-answer) "
              f"| mean n_answers {mean_na:.2f} | buckets {dict(card)}", file=sys.stderr)
    print("[webqsp] sample:", file=sys.stderr)
    for r in load_qa("train")[:3]:
        print(f"  {r['qid']}: {r['question']!r} -> {r['answers'][:3]} (n={r['n_answers']})",
              file=sys.stderr)


if __name__ == "__main__":
    main()
