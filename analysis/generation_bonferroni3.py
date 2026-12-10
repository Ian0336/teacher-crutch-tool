"""Same-task generation factorial: the three contrasts named before launch (B-C, A-D, mix
closed-book minus B) with Bonferroni-adjusted intervals for a family of three (appendix S12).

  python analysis/generation_bonferroni3.py
"""
from __future__ import annotations

from common import contrast, dump, per_q
from generation_2x2 import CELLS

LEVEL3 = 100 * (1 - 0.05 / 3)                       # 98.33%
TAIL = (100 - LEVEL3) / 2


def main() -> None:
    F = {k: per_q(CELLS[k]) for k in ("A", "B", "C", "D", "Mcb")}
    out = {"level_percent": LEVEL3, "contrasts": {}}
    for name, x, y in (("B-C", "B", "C"), ("A-D", "A", "D"), ("Mcb-B", "Mcb", "B")):
        c = contrast(F[x], F[y], levels=((2.5, 97.5), (TAIL, 100 - TAIL)))
        out["contrasts"][name] = {"mean": c["mean"], "ci95": c["ci95"], "ci_bonf3": c["ci_extra"][0],
                                  "bonf3_excludes_zero": bool(c["ci_extra"][0][0] > 0 or c["ci_extra"][0][1] < 0)}
        print(f"{name:6s} {c['mean']:+.4f}  95% [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]  "
              f"{LEVEL3:.2f}% [{c['ci_extra'][0][0]:+.4f},{c['ci_extra'][0][1]:+.4f}]")
    dump("generation_bonferroni3", out)


if __name__ == "__main__":
    main()
