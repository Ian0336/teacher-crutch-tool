"""Re-run the full-KG lesson builder's loop WITHOUT writing anything, to recount what the build
log reported (appendix S5): KG groups, lessons kept, groups dropped, lessons whose first phrasing
equalled an evaluation question (and were therefore reworded), and paraphrase fallbacks overall.
Also checks that the questions and answers of the regenerated lessons equal those of the saved
bank, in the same order.

  PYTHONPATH=src python analysis/fullkg_build_recount.py
"""
from __future__ import annotations

import json
import sys

from common import ROOT, dump

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import sample_eval_set  # noqa: E402
from load_metaqa import load_graph  # noqa: E402
from metaqa_composition import norm_q  # noqa: E402
from metaqa_fullkg_lessons import group_lesson, iter_kg_groups  # noqa: E402

ANS_CAP, VARIANTS = 8, 3          # argparse defaults of `metaqa_fullkg_lessons.py build`


def main() -> None:
    g = load_graph()
    base = [json.loads(l) for l in open(ROOT / "results/selection_runs/random.jsonl", encoding="utf-8") if l.strip()]
    saved = [json.loads(l) for l in open(ROOT / "results/selection_runs/random_fullkg.jsonl", encoding="utf-8") if l.strip()]
    saved_les = [r for r in saved if "#les" in str(r.get("qid", ""))]
    eval_q = {norm_q(r["question"]) for r in sample_eval_set(600, seed=0)}
    base_q = {norm_q(r["question"]) for r in base}
    seen = set(base_q) | eval_q
    groups = iter_kg_groups(g)
    lessons, n_eval_hits, n_fallback, n_dropped, n_base_hits, n_other_hits = [], 0, 0, 0, 0, 0
    from metaqa_composition import PARA_ATTR, PARA_MOVIE  # noqa: E402
    for head, rel, rev, tails in groups:
        row, k, hit_eval = group_lesson(head, rel, rev, tails, ANS_CAP, seen, eval_q, VARIANTS)
        n_eval_hits += int(hit_eval)
        if row is None:
            n_dropped += 1
            continue
        if k and not hit_eval:
            first = norm_q((PARA_MOVIE if rev else PARA_ATTR)[rel][0].format(n=head))
            n_base_hits += int(first in base_q)
            n_other_hits += int(first not in base_q)
        seen.add(norm_q(row["question"]))
        n_fallback += int(k > 0)
        lessons.append(row)
    same = [(a["question"], a["answers"]) for a in lessons] == [(b["question"], b["answers"]) for b in saved_les]
    out = {"kg_groups": len(groups), "lessons": len(lessons), "groups_dropped": n_dropped,
           "first_phrasing_equals_evaluation_question": n_eval_hits,
           "reworded_lessons_total": n_fallback,
           "reworded_first_phrasing_equals_training_question": n_base_hits,
           "reworded_other_collision": n_other_hits,
           "evaluation_questions": len(eval_q), "regenerated_questions_and_answers_equal_saved_bank": bool(same)}
    print(out)
    dump("fullkg_build_recount", out)


if __name__ == "__main__":
    main()
