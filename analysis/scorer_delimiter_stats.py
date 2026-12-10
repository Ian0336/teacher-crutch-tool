"""What the answer-splitting rule of the scorer does to names that contain a delimiter (appendix S2).

`eval_metaqa.split_pred` splits a prediction at `|`, comma, semicolon, line break and the word
"and" (`_SPLIT_RE`); gold names are normalized but never split. A predicted name that contains a
delimiter is therefore cut into pieces.

1. Gold names of the evaluation sets that the rule would cut (MetaQA 1,800 questions; WebQSP 1,582).
2. Generative arms (MetaQA): Hits@1 re-scored with a first-answer rule that keeps names intact --
   the output counts when it equals a gold name or STARTS with a gold name followed by a delimiter
   or the end of the output. Arm-minus-baseline contrasts under the saved rule and under this rule
   (same seeds, same paired bootstrap).
3. Generative arms (MetaQA): precision re-scored after protecting gold names from the split -- every
   occurrence of a gold name that contains a delimiter is kept as one emitted answer, the rest of
   the output is split as before. Contrasts under the saved rule and under this rule.

  PYTHONPATH=src python analysis/scorer_delimiter_stats.py
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np

from common import ROOT, RS, contrast, detail, dump
from sft_tables import ARMS, dirs

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import _SPLIT_RE, extract_answer_span, norm, sample_eval_set, split_pred  # noqa: E402

DELIM = r"\s*(?:\||,|;|\n|\band\b)"


def cut(name: str) -> bool:
    return len(split_pred(name)) > 1


def gold_stats(golds: dict[str, list[str]]) -> dict:
    names = [a for g in golds.values() for a in g]
    distinct = sorted(set(names))
    return {"questions": len(golds), "gold_names": len(names), "gold_names_cut": int(sum(cut(a) for a in names)),
            "share_of_gold_names_cut": float(np.mean([cut(a) for a in names])),
            "distinct_gold_names": len(distinct), "distinct_gold_names_cut": int(sum(cut(a) for a in distinct)),
            "questions_with_a_cut_gold_name": int(sum(any(cut(a) for a in g) for g in golds.values())),
            "questions_whose_every_gold_name_is_cut": int(sum(all(cut(a) for a in g) for g in golds.values())),
            "examples": [a for a in distinct if cut(a)][:5]}


def hit1_intact(pred: str, gold: list[str]) -> float:
    p = norm(extract_answer_span(pred))
    for g in {norm(x) for x in gold}:
        if p == g or re.match(re.escape(g) + DELIM, p):
            return 1.0
    return 0.0


def prec_protected(pred: str, gold: list[str]) -> float:
    text = extract_answer_span(pred)
    kept = []
    for g in sorted({str(x) for x in gold if cut(str(x))}, key=len, reverse=True):
        pat = re.compile(re.escape(g), re.IGNORECASE)
        if pat.search(text):
            kept.append(norm(g))
            text = pat.sub(" | ", text)
    pieces = {norm(x) for x in split_pred(text)} | set(kept)
    pieces.discard("")
    if not pieces:
        return 0.0
    return len(pieces & {norm(x) for x in gold}) / len(pieces)


def per_q_prec(run_dirs, gold):
    acc = {}
    for d in run_dirs:
        for r in detail(d):
            acc.setdefault(r["qid"], []).append((float(r["prec"]), prec_protected(r["pred"], gold[r["qid"]])))
    saved = {q: float(np.mean([a for a, _ in v])) for q, v in acc.items()}
    prot = {q: float(np.mean([b for _, b in v])) for q, v in acc.items()}
    changed = int(sum(abs(a - b) > 1e-12 for v in acc.values() for a, b in v))
    return saved, prot, changed, sum(len(v) for v in acc.values())


def per_q_intact(run_dirs, gold):
    acc = {}
    for d in run_dirs:
        for r in detail(d):
            acc.setdefault(r["qid"], []).append((float(r["hit1"]), hit1_intact(r["pred"], gold[r["qid"]])))
    saved = {q: float(np.mean([a for a, _ in v])) for q, v in acc.items()}
    intact = {q: float(np.mean([b for _, b in v])) for q, v in acc.items()}
    changed = int(sum(a != b for v in acc.values() for a, b in v))
    lowered = int(sum(b < a for v in acc.values() for a, b in v))
    return saved, intact, changed, lowered, sum(len(v) for v in acc.values())


PAIRS = [("split", "q_split", "q_random_expand_e3"), ("splitbad", "q_splitbad", "q_random_expand_e3"),
         ("clarify", "q_clarify", "q_random_all"), ("clarifybad", "q_clarifybad", "q_random_all"),
         ("kgexpl", "q_kgexpl", "q_random_expand_e3"), ("lessons", "q_lessons", "q_random_expand_e3"),
         ("lessonsfull", "q_lessonsfull", "q_random_expand_e3"), ("fullkg", "q_fullkg", "q_random_expand_e3"),
         ("aux", "q_aux", "q_random_expand_e3"), ("pool_original", "q_pool_original", "q_random_expand_e3"),
         ("Llama split", "l_split", "l_random_expand"), ("Llama splitbad", "l_splitbad", "l_random_expand"),
         ("Llama clarify", "l_clarify", "l_random_all"), ("Llama clarifybad", "l_clarifybad", "l_random_all"),
         ("Llama lessonsfull", "l_lessonsfull", "l_random_expand"), ("Llama fullkg", "l_fullkg", "l_random_expand")]


def main() -> None:
    out = {"split_rule": _SPLIT_RE.pattern}
    mq = {r["qid"]: [str(a) for a in r["answers"]] for r in sample_eval_set(600, seed=0)}
    out["metaqa_eval_gold"] = gold_stats(mq)
    wq = {}
    with open(ROOT / "data/webqsp/qa/qa_test.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                wq[r["qid"]] = [str(a) for a in r["answers"]]
    out["webqsp_test_gold"] = gold_stats(wq)
    for k in ("metaqa_eval_gold", "webqsp_test_gold"):
        g = out[k]
        print(f"{k}: {g['gold_names_cut']} of {g['gold_names']} gold names cut ({100 * g['share_of_gold_names_cut']:.2f}%); "
              f"questions with one {g['questions_with_a_cut_gold_name']} of {g['questions']}; every gold cut {g['questions_whose_every_gold_name_is_cut']}; e.g. {g['examples'][:3]}")

    # verifier candidates (the names a verifier can accept) that the rule would cut
    from common import MQ, WQ
    out["verifier_candidates"] = {}
    for name, d in (("metaqa", MQ / "twin_trainEV_testEV_seed0_dump"), ("webqsp", WQ / "wq_twin_trainEV_testEV_seed0_dump")):
        n = n_cut = n_gold = n_gold_cut = 0
        with open(d / "candidate_scores.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                gold = {norm(x) for x in r["gold"]}
                for c in r["candidates"]:
                    n += 1
                    isg = norm(c["candidate"]) in gold
                    n_gold += isg
                    if cut(c["candidate"]):
                        n_cut += 1
                        n_gold_cut += isg
        out["verifier_candidates"][name] = {"candidates": n, "cut": n_cut, "share_cut": n_cut / n, "gold_candidates": int(n_gold), "gold_candidates_cut": int(n_gold_cut)}
        print(f"verifier candidates {name}: {n_cut} of {n} cut ({100 * n_cut / n:.2f}%); gold candidates cut {n_gold_cut} of {n_gold}")

    cache = {}

    def get(key):
        if key not in cache:
            cache[key] = per_q_intact(dirs(*ARMS[key]), mq)
        return cache[key]

    out["generative_hits1"] = {}
    worst_cell = worst_con = 0.0
    for lab, a, b in PAIRS:
        sa, ia, ch_a, lo_a, n_a = get(a)
        sb, ib, ch_b, lo_b, n_b = get(b)
        cs, ci = contrast(sa, sb), contrast(ia, ib)
        out["generative_hits1"][lab] = {"saved": {"arm": cs["a_mean"], "base": cs["b_mean"], "delta": cs["mean"], "ci95": cs["ci95"]},
                                        "names_intact": {"arm": ci["a_mean"], "base": ci["b_mean"], "delta": ci["mean"], "ci95": ci["ci95"]},
                                        "arm_question_seed_pairs_changed": ch_a, "arm_pairs_lowered": lo_a, "arm_pairs": n_a,
                                        "base_question_seed_pairs_changed": ch_b, "base_pairs_lowered": lo_b, "base_pairs": n_b,
                                        "delta_change": ci["mean"] - cs["mean"]}
        worst_cell = max(worst_cell, abs(ci["a_mean"] - cs["a_mean"]), abs(ci["b_mean"] - cs["b_mean"]))
        worst_con = max(worst_con, abs(ci["mean"] - cs["mean"]))
        print(f"{lab:18s} saved {cs['a_mean']:.4f} vs {cs['b_mean']:.4f}: {cs['mean']:+.4f} | intact {ci['a_mean']:.4f} vs {ci['b_mean']:.4f}: "
              f"{ci['mean']:+.4f} [{ci['ci95'][0]:+.4f},{ci['ci95'][1]:+.4f}] | pairs changed arm {ch_a}/{n_a} (lowered {lo_a}) base {ch_b}/{n_b}")
    pc = {}

    def getp(key):
        if key not in pc:
            pc[key] = per_q_prec(dirs(*ARMS[key]), mq)
        return pc[key]

    out["generative_precision"] = {}
    wp_cell = wp_con = 0.0
    for lab, a, b in PAIRS:
        sa, pa, ch_a, n_a = getp(a)
        sb, pb, ch_b, n_b = getp(b)
        cs, cp = contrast(sa, sb), contrast(pa, pb)
        out["generative_precision"][lab] = {"saved": {"arm": cs["a_mean"], "base": cs["b_mean"], "delta": cs["mean"], "ci95": cs["ci95"]},
                                            "gold_names_protected": {"arm": cp["a_mean"], "base": cp["b_mean"], "delta": cp["mean"], "ci95": cp["ci95"]},
                                            "arm_question_seed_pairs_changed": ch_a, "arm_pairs": n_a,
                                            "base_question_seed_pairs_changed": ch_b, "base_pairs": n_b,
                                            "delta_change": cp["mean"] - cs["mean"]}
        wp_cell = max(wp_cell, abs(cp["a_mean"] - cs["a_mean"]), abs(cp["b_mean"] - cs["b_mean"]))
        wp_con = max(wp_con, abs(cp["mean"] - cs["mean"]))
        print(f"precision {lab:18s} saved {cs['a_mean']:.4f} vs {cs['b_mean']:.4f}: {cs['mean']:+.4f} | protected {cp['a_mean']:.4f} vs {cp['b_mean']:.4f}: "
              f"{cp['mean']:+.4f} [{cp['ci95'][0]:+.4f},{cp['ci95'][1]:+.4f}] | pairs changed arm {ch_a}/{n_a} base {ch_b}/{n_b}")
    out["generative_precision_largest_cell_change"] = wp_cell
    out["generative_precision_largest_contrast_change"] = wp_con
    print(f"precision: largest cell change {wp_cell:.4f}; largest contrast change {wp_con:.4f}")

    # WebQSP generative arms (Qwen3-8B): lessons vs random [expand]; low- vs high-cardinality subsets
    WR = RS / "webqsp_runs"
    wrun = lambda tag, seeds: [WR / f"Qwen3-8B__{tag}_seed{s}" for s in seeds]
    out["webqsp_generative_hits1"] = {}
    for lab, a, b, seeds in (("lessons vs random [expand]", "random_lessons_texpand", "random_texpand", (0, 1, 2)),
                             ("nans_low vs nans_high [first]", "nans_low", "nans_high", (0, 1, 2)),
                             ("nans_low vs nans_high [expand]", "nans_low_texpand", "nans_high_texpand", (0, 1, 2))):
        sa, ia, ch_a, lo_a, n_a = per_q_intact(wrun(a, seeds), wq)
        sb, ib, ch_b, lo_b, n_b = per_q_intact(wrun(b, seeds), wq)
        cs, ci = contrast(sa, sb), contrast(ia, ib)
        out["webqsp_generative_hits1"][lab] = {"saved": {"arm": cs["a_mean"], "base": cs["b_mean"], "delta": cs["mean"], "ci95": cs["ci95"]},
                                               "names_intact": {"arm": ci["a_mean"], "base": ci["b_mean"], "delta": ci["mean"], "ci95": ci["ci95"]},
                                               "arm_question_seed_pairs_changed": ch_a, "arm_pairs": n_a,
                                               "base_question_seed_pairs_changed": ch_b, "base_pairs": n_b,
                                               "delta_change": ci["mean"] - cs["mean"]}
        print(f"WebQSP {lab:32s} saved {cs['a_mean']:.4f} vs {cs['b_mean']:.4f}: {cs['mean']:+.4f} | intact {ci['a_mean']:.4f} vs {ci['b_mean']:.4f}: "
              f"{ci['mean']:+.4f} [{ci['ci95'][0]:+.4f},{ci['ci95'][1]:+.4f}] | pairs changed arm {ch_a}/{n_a} base {ch_b}/{n_b}")
    out["generative_hits1_largest_cell_change"] = worst_cell
    out["generative_hits1_largest_contrast_change"] = worst_con
    print(f"largest cell change {worst_cell:.4f}; largest contrast change {worst_con:.4f}")
    dump("scorer_delimiter_stats", out)


if __name__ == "__main__":
    main()
