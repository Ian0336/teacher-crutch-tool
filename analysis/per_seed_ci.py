"""Per-seed contrasts with a question-level bootstrap interval for each training seed (appendix S11).

Arm seed s is compared with baseline seed s on the same evaluation questions; 10,000 question
resamples per seed (percentile interval). Covers every row of main-paper Table 6, the Llama
arms of Table 5, and the Llama verifier.

  python analysis/per_seed_ci.py
"""
from __future__ import annotations

from common import MQ, WQ, contrast, dump, per_q
from generation_2x2 import CELLS as GEN
from sft_tables import ARMS, dirs

V = {"A": "trainEV_testEV", "B": "trainEV_testNOEV", "C": "trainNOEV_testNOEV", "D": "trainNOEV_testEV"}


def vdirs(root, prefix, cell):
    return [root / f"{prefix}_{V[cell]}_seed{s}" for s in (0, 1)]


ROWS = [  # label, metric, arm run dirs, baseline run dirs
    ("split (Qwen)", "hit1", dirs(*ARMS["q_split"]), dirs(*ARMS["q_random_expand_e3"])),
    ("clarify (Qwen)", "hit1", dirs(*ARMS["q_clarify"]), dirs(*ARMS["q_random_all"])),
    ("lessons (Qwen)", "hit1", dirs(*ARMS["q_lessons"]), dirs(*ARMS["q_random_expand_e3"])),
    ("lessonsfull (Qwen)", "hit1", dirs(*ARMS["q_lessonsfull"]), dirs(*ARMS["q_random_expand_e3"])),
    ("fullkg (Qwen)", "hit1", dirs(*ARMS["q_fullkg"]), dirs(*ARMS["q_random_expand_e3"])),
    ("generation B-C (Qwen)", "hit1", GEN["B"], GEN["C"]),
    ("generation A-D (Qwen)", "hit1", GEN["A"], GEN["D"]),
    ("verifier B-C (MetaQA)", "f1", vdirs(MQ, "twin", "B"), vdirs(MQ, "twin", "C")),
    ("verifier A-D (MetaQA)", "f1", vdirs(MQ, "twin", "A"), vdirs(MQ, "twin", "D")),
    ("verifier B-C (WebQSP)", "f1", vdirs(WQ, "wq_twin", "B"), vdirs(WQ, "wq_twin", "C")),
    ("verifier A-D (WebQSP)", "f1", vdirs(WQ, "wq_twin", "A"), vdirs(WQ, "wq_twin", "D")),
    ("split (Llama)", "hit1", dirs(*ARMS["l_split"]), dirs(*ARMS["l_random_expand"])),
    ("clarify (Llama)", "hit1", dirs(*ARMS["l_clarify"]), dirs(*ARMS["l_random_all"])),
    ("lessonsfull (Llama)", "hit1", dirs(*ARMS["l_lessonsfull"]), dirs(*ARMS["l_random_expand"])),
    ("fullkg (Llama)", "hit1", dirs(*ARMS["l_fullkg"]), dirs(*ARMS["l_random_expand"])),
    ("Llama verifier B-C (MetaQA)", "f1", vdirs(MQ, "llama_twin", "B"), vdirs(MQ, "llama_twin", "C")),
    ("Llama verifier A-D (MetaQA)", "f1", vdirs(MQ, "llama_twin", "A"), vdirs(MQ, "llama_twin", "D")),
]


def main() -> None:
    out = {"rows": {}}
    cells = excl = 0
    for label, metric, a, b in ROWS:
        assert len(a) == len(b), label
        per = []
        for da, db in zip(a, b):
            c = contrast(per_q([da], metric), per_q([db], metric))
            per.append({"delta": c["mean"], "ci95": c["ci95"], "excludes_zero": c["excludes_zero"]})
            cells += 1
            excl += c["excludes_zero"]
        out["rows"][label] = {"metric": metric, "per_seed": per, "same_sign": len({x["delta"] > 0 for x in per}) == 1}
        print(f"{label:30s} " + "  ".join(f"{x['delta']:+.4f} [{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]{'' if x['excludes_zero'] else ' (incl. 0)'}" for x in per))
    out["cells"] = cells
    out["cells_excluding_zero"] = int(excl)
    out["cells_including_zero"] = [f"{k}, seed {i}" for k, v in out["rows"].items() for i, x in enumerate(v["per_seed"]) if not x["excludes_zero"]]
    out["rows_with_same_sign_in_every_seed"] = sum(v["same_sign"] for v in out["rows"].values())
    print(f"cells {cells}; excluding zero {excl}; including zero: {out['cells_including_zero']}; same sign in every seed: {out['rows_with_same_sign_in_every_seed']} of {len(ROWS)} rows")
    dump("per_seed_ci", out)


if __name__ == "__main__":
    main()
