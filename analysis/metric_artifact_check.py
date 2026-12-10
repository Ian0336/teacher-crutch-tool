"""Check of the S1.3 metric-artifact table (first -> all target), from saved evaluations only.

An earlier version of appendix S1.3 printed Hits@1 / precision / recall that are Qwen3-8B two-seed
(seeds 0, 1) means, and an Entity-F1 column (0.0811 -> 0.1183, "+46%") that does not match the
Qwen3-8B files. This script prints, for Qwen3-8B and Qwen3-0.6B, the seed means of the four metrics
for random [first], random [all] and composite_high_strat [all], and the paired first -> all
differences on Qwen3-8B (seed-averaged per-question scores, question bootstrap).

  python analysis/metric_artifact_check.py
"""
from __future__ import annotations

import json

import numpy as np

from common import RUNS, contrast, dump, per_q, read_json

ARMS = {"random [first]": "random", "random [all]": "random_tall", "composite_high_strat [all]": "composite_high_strat_tall"}


def seed_means(model, tag, seeds):
    out = {}
    for key in ("hit1", "prec", "rec", "f1"):
        vals = []
        for s in seeds:
            p = RUNS / f"{model}__{tag}_seed{s}" / "eval.json"
            if not p.exists():
                return None
            vals.append(read_json(p)["metrics"]["overall"].get(key))
        out[key] = None if any(v is None for v in vals) else float(np.mean(vals))
    return out


def main():
    res = {"seed_means": {}, "qwen8b_all_minus_first": {}}
    for model in ("Qwen3-8B", "Qwen3-0.6B"):
        for name, tag in ARMS.items():
            for seeds in ((0, 1), (0, 1, 2)):
                m = seed_means(model, tag, seeds)
                if m:
                    res["seed_means"][f"{model} | {name} | seeds {seeds}"] = m
                    print(f"{model:11s} {name:28s} seeds {seeds}: " + "  ".join(f"{k} {v:.4f}" if v is not None else f"{k} n/a" for k, v in m.items()))
    for seeds in ((0, 1), (0, 1, 2)):
        for key in ("hit1", "prec", "rec", "f1"):
            a = per_q([RUNS / f"Qwen3-8B__random_tall_seed{s}" for s in seeds], key)
            b = per_q([RUNS / f"Qwen3-8B__random_seed{s}" for s in seeds], key)
            r = contrast(a, b)
            res["qwen8b_all_minus_first"][f"{key} seeds {seeds}"] = r
            print(f"Qwen3-8B random [all] - random [first], {key}, seeds {seeds}: {r['mean']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]  ({r['b_mean']:.4f} -> {r['a_mean']:.4f}, {100 * (r['a_mean'] / r['b_mean'] - 1):+.1f}%)")
    dump("metric_artifact_check", res)


if __name__ == "__main__":
    main()
