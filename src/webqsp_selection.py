"""Stage 4 (WebQSP) — selection subsets for the cardinality-confound replication.

Pool = qa_train (~2.7k usable). With pool ≈ 2× budget there is no room for a
30-policy matrix; the core replication needs exactly the cardinality axis:
    random      uniform baseline (n=1500)
    nans_low    1500 smallest answer sets (mostly single-answer)
    nans_high   1500 largest answer sets
Subsets are training-ready jsonl (qid, question, answers) for sft_train --subset.

  python src/webqsp_selection.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

import config
from webqsp_load import load_qa


def write_subset(name: str, rows: list[dict]) -> dict:
    path = config.WEBQSP_SELECTION_DIR / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"qid": r["qid"], "hop": r["ncard"],   # hop := cardinality bucket
                                "question": r["question"], "answers": r["answers"]},
                               ensure_ascii=False) + "\n")
    card = Counter(r["ncard"] for r in rows)
    return {"n": len(rows), "mean_n_answers": round(sum(r["n_answers"] for r in rows) / len(rows), 2),
            "buckets": dict(card)}


def main() -> None:
    config.webqsp_ensure_dirs()
    pool = load_qa("train")
    budget = config.WEBQSP_SELECTION_BUDGET
    rng = np.random.default_rng(0)
    print(f"[webqsp-select] pool={len(pool)} budget={budget}", file=sys.stderr)

    by_nans = sorted(pool, key=lambda r: (r["n_answers"], r["qid"]))
    subsets = {
        "random": [pool[i] for i in rng.permutation(len(pool))[:budget]],
        "nans_low": by_nans[:budget],
        "nans_high": by_nans[-budget:],
    }
    summary = {name: write_subset(name, rows) for name, rows in subsets.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
