"""Bonferroni-adjusted intervals for the retrospective family of nine contrasts.

Family (grouped after the fact; it was not pre-specified): split, clarify, fullkg (Qwen3-8B,
Hits@1, 3 seeds) and, for each of MetaQA and WebQSP, the verifier's B-C, A-D and interaction
(set-F1, 2 seeds). Familywise 95% -> each interval at 1 - 0.05/9 = 99.44% (percentiles
0.278 / 99.722). Same paired question-level bootstrap as everywhere else, conditional on the
trained seeds. Because the tails are thin, intervals are computed with 100,000 resamples; the
10,000-resample intervals are printed next to them.

  python analysis/bonferroni9.py
"""
from __future__ import annotations

import numpy as np

from common import MQ, RUNS, WQ, boot, dump, per_q, rel

K = 9
A_LO = 100 * 0.05 / K / 2
LEVELS = ((2.5, 97.5), (A_LO, 100 - A_LO))
q8 = lambda stub, n=3: [RUNS / f"Qwen3-8B__{stub}_seed{s}" for s in range(n)]
mq = lambda cell: [MQ / f"twin_{cell}_seed{s}" for s in (0, 1)]
wq = lambda cell: [WQ / f"wq_twin_{cell}_seed{s}" for s in (0, 1)]


def diff(a, b):
    qs = sorted(set(a) & set(b))
    return np.array([a[q] - b[q] for q in qs])


def main() -> None:
    e3, tall = per_q(q8("random_e3_texpand")), per_q(q8("random_tall"))
    fam = {"split": diff(per_q(q8("random_split")), e3),
           "clarify": diff(per_q(q8("random_clarify_tclarify")), tall),
           "fullkg": diff(per_q(q8("random_fullkg_texpand")), e3)}
    for ds, cell in (("metaqa", mq), ("webqsp", wq)):
        A, B = per_q(cell("trainEV_testEV"), "f1"), per_q(cell("trainEV_testNOEV"), "f1")
        C, D = per_q(cell("trainNOEV_testNOEV"), "f1"), per_q(cell("trainNOEV_testEV"), "f1")
        qs = sorted(A)
        fam[f"{ds}_B-C"] = np.array([B[q] - C[q] for q in qs])
        fam[f"{ds}_A-D"] = np.array([A[q] - D[q] for q in qs])
        fam[f"{ds}_interaction"] = np.array([(A[q] - D[q]) - (B[q] - C[q]) for q in qs])
    assert len(fam) == K
    out = {"family_size": K, "level": 1 - 0.05 / K, "percentiles": [A_LO, 100 - A_LO], "contrasts": {}}
    print(f"family of {K}; per-contrast level {100 * (1 - 0.05 / K):.2f}% (percentiles {A_LO:.3f} / {100 - A_LO:.3f})")
    for name, d in fam.items():
        (lo95, hi95), (lo, hi) = boot(d, levels=LEVELS, n_boot=100000)
        _, (lo10, hi10) = boot(d, levels=LEVELS, n_boot=10000)
        out["contrasts"][name] = {"mean": float(d.mean()), "n": len(d), "ci95": [lo95, hi95], "ci_bonf9": [lo, hi],
                                  "ci_bonf9_10k": [lo10, hi10], "excludes_zero": bool(lo > 0 or hi < 0),
                                  "excludes_zero_10k": bool(lo10 > 0 or hi10 < 0)}
        print(f"{name:20s} mean {d.mean():+.4f} | 95% [{lo95:+.4f},{hi95:+.4f}] | 99.44% (100k) [{lo:+.4f},{hi:+.4f}]"
              f"{'*' if (lo > 0 or hi < 0) else ' '} | 99.44% (10k) [{lo10:+.4f},{hi10:+.4f}]")
    out["all_exclude_zero"] = all(c["excludes_zero"] for c in out["contrasts"].values())
    print("all nine exclude zero:", out["all_exclude_zero"])
    p = dump("bonferroni9", out)
    print(f"[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
