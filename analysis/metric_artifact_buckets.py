"""S1.3 companion: where does the first -> all set-F1 gain sit by answer-set cardinality?
Qwen3-8B, random [first] vs random [all], three seeds, per-question set-F1 from eval_detail.json.

  python analysis/metric_artifact_buckets.py
"""
from __future__ import annotations

import numpy as np

from common import RUNS, detail, dump

SEEDS = (0, 1, 2)
BUCKETS = (("n=1", 1, 1), ("n=2-3", 2, 3), ("n=4-8", 4, 8), ("n>=9", 9, 10**9))


def per_q(tag):
    acc, card = {}, {}
    for s in SEEDS:
        for r in detail(RUNS / f"Qwen3-8B__{tag}_seed{s}"):
            acc.setdefault(r["qid"], []).append(float(r["f1"]))
            n = r.get("n_answers")
            if n is None:
                n = len(r.get("gold", []))
            card[r["qid"]] = int(n)
    return {q: float(np.mean(v)) for q, v in acc.items()}, card


def main():
    first, card = per_q("random")
    allt, _ = per_q("random_tall")
    out = {}
    for name, lo, hi in BUCKETS:
        qs = [q for q in first if q in allt and lo <= card[q] <= hi]
        a = float(np.mean([first[q] for q in qs])); b = float(np.mean([allt[q] for q in qs]))
        out[name] = {"n": len(qs), "f1_first": a, "f1_all": b, "diff": b - a, "ratio": (b / a) if a else None}
        print(f"{name:6s} n={len(qs):4d}  set-F1 first {a:.4f} -> all {b:.4f}  diff {b - a:+.4f}  ratio {b / a if a else float('nan'):.2f}")
    qs = [q for q in first if q in allt]
    print(f"all    n={len(qs):4d}  set-F1 first {np.mean([first[q] for q in qs]):.4f} -> all {np.mean([allt[q] for q in qs]):.4f}")
    dump("metric_artifact_buckets", out)


if __name__ == "__main__":
    main()
