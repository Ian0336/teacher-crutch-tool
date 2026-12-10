"""Sizes of the lesson banks and training cost (appendix S4, S5). Offline: bank files and train_meta.json.

For each bank: lesson rows (qid contains "#les"), base QA rows, the expanded training pairs under
`--target expand --expand-k 4` (one pair per stored answer, at most four), how many lessons store
more than four answers or reach the cap of eight, and the recorded training time.

  python analysis/lesson_bank_counts.py
"""
from __future__ import annotations

import json

import numpy as np

from common import ROOT, RUNS, dump, read_json

SEL = ROOT / "results/selection_runs"
EXPAND_K, STORE_CAP = 4, 8
BANKS = {"lessons": ("random_lessons.jsonl", "random_lessons_texpand"),
         "lessonsfull": ("random_lessonsfull.jsonl", "random_lessonsfull_texpand"),
         "fullkg": ("random_fullkg.jsonl", "random_fullkg_texpand"),
         "fullkg26k (KG-random control)": ("random_fullkg26k.jsonl", None),
         "aux": ("random_aux.jsonl", "random_aux_texpand"),
         "pool_original": ("pool_original.jsonl", "pool_original_texpand"),
         "random [expand] baseline": ("random.jsonl", "random_e3_texpand")}


def main() -> None:
    out = {}
    for name, (f, run) in BANKS.items():
        p = SEL / f
        if not p.exists():
            print(f"[skip] {f} not found")
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        les = [r for r in rows if "#les" in str(r.get("qid", ""))]
        other = [r for r in rows if "#les" not in str(r.get("qid", ""))]
        pairs = lambda rs: int(sum(min(EXPAND_K, max(1, len(r["answers"]))) for r in rs))
        d = {"rows": len(rows), "lesson_rows": len(les), "other_rows": len(other),
             "expanded_pairs_lessons": pairs(les), "expanded_pairs_other": pairs(other), "expanded_pairs_total": pairs(rows)}
        if les:
            n = np.array([len(r["answers"]) for r in les])
            d |= {"mean_answers_per_lesson": float(n.mean()), "lessons_with_more_than_4_answers": int((n > EXPAND_K).sum()),
                  "lessons_at_cap_8": int((n >= STORE_CAP).sum()), "max_answers_stored": int(n.max())}
            if name in ("lessons", "lessonsfull"):      # path-mined banks: lessons carry the qid of their source question
                from collections import Counter
                per = Counter(str(r["qid"]).split("#")[0] for r in les)
                d |= {"lesson_source_questions": len(per), "max_lessons_per_source_question": max(per.values()),
                      "source_questions_by_hop": {str(h): c for h, c in sorted(Counter(int(q[0]) for q in per).items())}}
            if "aux" not in name:
                d["lessons_added_over_baseline_ratio_rows"] = d["expanded_pairs_total"] / 7164
        if run:
            metas = [read_json(RUNS / f"Qwen3-8B__{run}_seed{s}" / "train_meta.json") for s in (0, 1, 2)]
            d |= {"train_meta_n_examples": metas[0]["n_examples"], "train_meta_n_rows": metas[0]["n_rows"],
                  "train_seconds_per_seed": [m["train_seconds"] for m in metas], "train_seconds_mean": float(np.mean([m["train_seconds"] for m in metas]))}
        if not les:
            d["rows_added_to_the_3000_training_questions"] = len(rows) - 3000 if name == "aux" else None
            d["expanded_pairs_added"] = d["expanded_pairs_total"] - 7164 if name == "aux" else None
        out[name] = d
        print(f"[{name}] " + ", ".join(f"{k}={v if not isinstance(v, float) else round(v, 2)}" for k, v in d.items() if k != "train_seconds_per_seed"))
    if "fullkg" in out and "lessonsfull" in out:
        out["ratios"] = {"fullkg_over_lessonsfull_train_seconds": out["fullkg"]["train_seconds_mean"] / out["lessonsfull"]["train_seconds_mean"],
                         "fullkg_over_lessonsfull_expanded_pairs": out["fullkg"]["expanded_pairs_total"] / out["lessonsfull"]["expanded_pairs_total"],
                         "fullkg_over_baseline_train_seconds": out["fullkg"]["train_seconds_mean"] / out["random [expand] baseline"]["train_seconds_mean"]}
        print("[ratios]", {k: round(v, 3) for k, v in out["ratios"].items()})
    dump("lesson_bank_counts", out)


if __name__ == "__main__":
    main()
