"""Precision next to Hits@1 for the arms of Tables 2-5 and the generation arms, each against its
matched baseline (appendix S1.5). Precision = share of distinct emitted answers that are gold.
Per-question scores averaged over seeds, paired by qid, 10,000 question bootstraps.

  python analysis/precision_table.py
"""
from __future__ import annotations

from common import contrast, dump, per_q
from generation_2x2 import CELLS
from sft_tables import ARMS, dirs

ROWS = [  # (group, label, arm dirs, baseline dirs, baseline label)
    ("Qwen3-8B, Tables 2 and 4", "split", "q_split", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "splitbad", "q_splitbad", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "clarify", "q_clarify", "q_random_all", "random [all]"),
    ("Qwen3-8B, Tables 2 and 4", "clarifybad", "q_clarifybad", "q_random_all", "random [all]"),
    ("Qwen3-8B, Tables 2 and 4", "kgexpl", "q_kgexpl", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "lessons", "q_lessons", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "lessonsfull", "q_lessonsfull", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "fullkg", "q_fullkg", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "aux", "q_aux", "q_random_expand_e3", "random [expand]"),
    ("Qwen3-8B, Tables 2 and 4", "pool_original", "q_pool_original", "q_random_expand_e3", "random [expand]"),
    ("Llama-3.1-8B, Table 5", "split", "l_split", "l_random_expand", "random [expand]"),
    ("Llama-3.1-8B, Table 5", "splitbad", "l_splitbad", "l_random_expand", "random [expand]"),
    ("Llama-3.1-8B, Table 5", "clarify", "l_clarify", "l_random_all", "random [all]"),
    ("Llama-3.1-8B, Table 5", "clarifybad", "l_clarifybad", "l_random_all", "random [all]"),
    ("Llama-3.1-8B, Table 5", "lessonsfull", "l_lessonsfull", "l_random_expand", "random [expand]"),
    ("Llama-3.1-8B, Table 5", "fullkg", "l_fullkg", "l_random_expand", "random [expand]"),
]
GEN = [("Generation factorial, closed-book test", "evidence in every row (B)", "B", "C", "plain QA (C)"),
       ("Generation factorial, closed-book test", "50% plain-QA mix", "Mcb", "C", "plain QA (C)"),
       ("Generation factorial, closed-book test", "wrong-content twin (v2)", "Bbad2", "C", "plain QA (C)"),
       ("Generation factorial, evidence at test", "evidence in every row (A)", "A", "D", "plain QA (D)"),
       ("Generation factorial, evidence at test", "50% plain-QA mix", "Mev", "D", "plain QA (D)"),
       ("Generation factorial, evidence at test", "wrong-content twin (v2)", "Abad2", "D", "plain QA (D)")]


def row(group, label, a_dirs, b_dirs, base_label):
    r = {"group": group, "arm": label, "baseline": base_label}
    for m in ("hit1", "prec"):
        c = contrast(per_q(a_dirs, m), per_q(b_dirs, m))
        r[m] = {"arm": c["a_mean"], "base": c["b_mean"], "delta": c["mean"], "ci95": c["ci95"], "excludes_zero": c["excludes_zero"]}
    return r


def main() -> None:
    rows = [row(g, lab, dirs(*ARMS[a]), dirs(*ARMS[b]), bl) for g, lab, a, b, bl in ROWS]
    rows += [row(g, lab, CELLS[a], CELLS[b], bl) for g, lab, a, b, bl in GEN]
    for r in rows:
        h, p = r["hit1"], r["prec"]
        print(f"{r['group'][:22]:22s} {r['arm']:26s} Hits@1 {h['arm']:.4f} ({h['delta']:+.4f} [{h['ci95'][0]:+.4f},{h['ci95'][1]:+.4f}]) | "
              f"precision {p['arm']:.4f} base {p['base']:.4f} ({p['delta']:+.4f} [{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}]){'*' if p['excludes_zero'] else ''}")
    same_sign = sum((r["hit1"]["delta"] > 0) == (r["prec"]["delta"] > 0) for r in rows)
    out = {"rows": rows, "rows_total": len(rows), "rows_where_precision_and_hits1_deltas_share_sign": same_sign,
           "rows_differing_in_sign": [f"{r['group']} | {r['arm']}" for r in rows if (r["hit1"]["delta"] > 0) != (r["prec"]["delta"] > 0)],
           "rows_differing_in_significance": [f"{r['group']} | {r['arm']}" for r in rows if r["hit1"]["excludes_zero"] != r["prec"]["excludes_zero"]]}
    print("same sign:", same_sign, "of", len(rows), "| differ in sign:", out["rows_differing_in_sign"], "| differ in significance:", out["rows_differing_in_significance"])
    dump("precision_table", out)


if __name__ == "__main__":
    main()
