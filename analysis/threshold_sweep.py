"""Acceptance-threshold sweep of the verifier factorial (threshold on logit(yes) - logit(no)).

Reads the saved threshold_sweep.json of every cell (thresholds -4..+4; the paper uses 0) and
reports, per threshold, the seed-mean set-F1 of cells A/B/C/D and whether the orderings
B < C < A and D < C hold in each training seed. MetaQA cells apply the top-path fallback exactly
as in Table 3.

  python analysis/threshold_sweep.py
"""
from __future__ import annotations

import numpy as np

from common import MQ, WQ, dump, read_json, rel

CELLS = {"A": "trainEV_testEV", "B": "trainEV_testNOEV", "C": "trainNOEV_testNOEV", "D": "trainNOEV_testEV"}
SETS = {"qwen_metaqa": (MQ, "twin_{c}_seed{s}"), "qwen_webqsp": (WQ, "wq_twin_{c}_seed{s}"),
        "llama_metaqa": (MQ, "llama_twin_{c}_seed{s}")}


def main() -> None:
    out = {}
    for name, (base, pat) in SETS.items():
        sw = {(k, s): {float(e["threshold"]): float(e["metrics"]["overall"]["f1"])
                       for e in read_json(base / pat.format(c=c, s=s) / "threshold_sweep.json")}
              for k, c in CELLS.items() for s in (0, 1)}
        ths = sorted(sw[("A", 0)])
        rows = {}
        print(f"== {name}")
        for t in ths:
            cell = {k: float(np.mean([sw[(k, s)][t] for s in (0, 1)])) for k in CELLS}
            bca = [bool(sw[("B", s)][t] < sw[("C", s)][t] < sw[("A", s)][t]) for s in (0, 1)]
            dc = [bool(sw[("D", s)][t] < sw[("C", s)][t]) for s in (0, 1)]
            rows[f"{t:+.0f}"] = {"cells": cell, "B_lt_C_lt_A_per_seed": bca, "D_lt_C_per_seed": dc,
                                 "B-C": cell["B"] - cell["C"], "A-D": cell["A"] - cell["D"]}
            print(f"   t={t:+.0f}: " + " ".join(f"{k} {v:.3f}" for k, v in cell.items())
                  + f" | B-C {cell['B'] - cell['C']:+.3f} A-D {cell['A'] - cell['D']:+.3f} | B<C<A per seed {bca} | D<C per seed {dc}")
        out[name] = {"thresholds": rows,
                     "B_lt_C_lt_A_all_thresholds_all_seeds": all(all(r["B_lt_C_lt_A_per_seed"]) for r in rows.values()),
                     "D_lt_C_all_thresholds_all_seeds": all(all(r["D_lt_C_per_seed"]) for r in rows.values())}
        print(f"   B<C<A at every threshold and seed: {out[name]['B_lt_C_lt_A_all_thresholds_all_seeds']}; "
              f"D<C at every threshold and seed: {out[name]['D_lt_C_all_thresholds_all_seeds']}")
    p = dump("threshold_sweep", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
