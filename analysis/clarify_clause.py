"""Clause-copy diagnostic for the output-coupled arm (Section 5 of the paper).

`clarify` / `clarifybad` generations have the form "<clause(s)> => <answer enumeration>". For
every structured generation (one that contains "=>") across the three Qwen3-8B training seeds,
check whether the first enumerated answer appears verbatim (case- and whitespace-normalised) in
the model's own preceding clause.

  PYTHONPATH=src python analysis/clarify_clause.py
"""
from __future__ import annotations

import sys

from common import ROOT, RUNS, detail, dump, rel

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import norm, split_pred  # noqa: E402


def main() -> None:
    out = {}
    for arm in ("clarify", "clarifybad"):
        total = structured = copied = 0
        for s in range(3):
            for r in detail(RUNS / f"Qwen3-8B__random_{arm}_tclarify_seed{s}"):
                total += 1
                if "=>" not in r["pred"]:
                    continue
                structured += 1
                clause, answers = r["pred"].rsplit("=>", 1)
                items = split_pred(answers)
                copied += bool(items) and norm(items[0]) in norm(clause)
        out[arm] = {"generations": total, "structured": structured, "first_answer_in_own_clause": copied,
                    "share": copied / structured if structured else None}
        print(f"{arm:11s} generations {total} | structured {structured} | first answer verbatim in own clause {copied} "
              f"({100 * copied / structured:.2f}%)")
    p = dump("clarify_clause", out)
    print(f"[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
