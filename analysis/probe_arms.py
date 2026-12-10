"""S9: the arms that probe other accounts of the lesson gain, and the Qwen3-4B pilot of the
full-KG plan (rows 9c and 9f of PREDICTIONS.md).

  probe arms (Qwen3-8B, Hits@1, paired question-level bootstrap over seed-averaged scores):
    path2_ti2, lessons[pre1], lessons_gaterel   vs  random_lessons [expand]  (and vs random [expand])
    merge_lessons (lambda = 0)                  vs  random [expand]
    disc, discrand                              vs  random [expand], on questions with >= 4 gold
                                                    answers (the plan's decision subset) and overall;
                                                    disc vs discrand
  4B pilot (Qwen3-4B, two seeds): fullkg and fullkg26k (KG-random, count-matched) vs random [expand],
    overall and hop-1.

  python analysis/probe_arms.py
"""
from __future__ import annotations

import re
from collections import Counter

from common import RUNS, contrast, detail, dump, hops, per_q, read_json

_SPLIT = re.compile(r"\s*(?:\||,|;|\n|\band\b)\s*")          # the scorer's split rule (src/eval_metaqa.py)

Q8, Q4 = "Qwen3-8B", "Qwen3-4B"


def seeds_of(model, stub):
    return sorted(int(p.name.rsplit("seed", 1)[1]) for p in RUNS.glob(f"{model}__{stub}_seed*") if (p / "eval_detail.json").exists())


def con(model, a, b, seeds, qids=None):
    c = contrast(per_q([RUNS / f"{model}__{a}_seed{s}" for s in seeds]), per_q([RUNS / f"{model}__{b}_seed{s}" for s in seeds]), qids)
    return {"seeds": list(seeds), "n": c["n"], "arm": c["a_mean"], "base": c["b_mean"], "delta": c["mean"], "ci95": c["ci95"],
            "excludes_zero": c["excludes_zero"]}


def show(tag, r):
    print(f"{tag:58s} seeds {r['seeds']} n={r['n']:4d}  {r['base']:.4f} -> {r['arm']:.4f}  {r['delta']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]")


def main() -> None:
    out = {"probe_arms": {}, "disc": {}, "pilot_4b": {}}
    for arm in ("random_path2_ti2_texpand", "random_lessons_texpand_pre1", "random_lessons_gaterel_texpand"):
        out["probe_arms"][arm] = {}
        for base in ("random_lessons_texpand", "random_e3_texpand"):
            common = sorted(set(seeds_of(Q8, arm)) & set(seeds_of(Q8, base)))
            for name, ss in (("all_seeds", common), ("seeds_0_1", [s for s in common if s < 2])):
                r = con(Q8, arm, base, ss)
                out["probe_arms"][arm][f"vs_{base}__{name}"] = r
                show(f"{arm} vs {base} ({name})", r)
    ss = seeds_of(Q8, "merge_lessons_lam0_texpand")
    out["probe_arms"]["merge_lessons_lam0_texpand"] = {"vs_random_e3_texpand": con(Q8, "merge_lessons_lam0_texpand", "random_e3_texpand", ss)}
    show("merge_lessons_lam0 vs random_e3_texpand", out["probe_arms"]["merge_lessons_lam0_texpand"]["vs_random_e3_texpand"])

    d0 = detail(RUNS / f"{Q8}__random_e3_texpand_seed0")
    high = [r["qid"] for r in d0 if int(r["n_answers"]) >= 4]
    out["disc"]["n_questions_with_4_or_more_answers"] = len(high)
    for name, ss in (("seeds_0_1", (0, 1)), ("all_seeds", tuple(seeds_of(Q8, "random_disc_tdisc")))):
        for tag, a, b in (("disc_vs_random", "random_disc_tdisc", "random_e3_texpand"), ("discrand_vs_random", "random_discrand_tdisc", "random_e3_texpand"),
                          ("disc_vs_discrand", "random_disc_tdisc", "random_discrand_tdisc")):
            for sub, qs in (("n_ge_4", high), ("overall", None)):
                r = con(Q8, a, b, ss, qs)
                out["disc"][f"{tag}__{sub}__{name}"] = r
                show(f"{tag} {sub} ({name})", r)

    # fallback mass: wrong first answers on the >= 4-answer questions that fall in the baseline's 15 most
    # frequent wrong first answers (ties at the cut broken alphabetically), seeds 0-1 as in the plan
    def wrong_first(stub, seeds):
        c, n_err = Counter(), 0
        for s_ in seeds:
            for r in detail(RUNS / f"{Q8}__{stub}_seed{s_}"):
                if r["qid"] in hs and r["hit1"] == 0:
                    n_err += 1
                    parts = [x for x in _SPLIT.split(r["pred"].split("=>")[-1].strip()) if x.strip()]
                    c[re.sub(r"\s+", " ", parts[0].strip().lower()) if parts else ""] += 1
        return c, n_err
    hs = set(high)
    cb, eb = wrong_first("random_e3_texpand", (0, 1))
    top = [a for a, _ in sorted(cb.items(), key=lambda kv: (-kv[1], kv[0]))[:15]]
    fm = {"seeds": [0, 1], "question_seed_pairs": 2 * len(high), "top15_baseline_wrong_first_answers": top,
          "count_at_rank_15": cb[top[-1]], "answers_tied_at_rank_15": sum(1 for v in cb.values() if v == cb[top[-1]])}
    for tag, stub in (("random", "random_e3_texpand"), ("disc", "random_disc_tdisc"), ("discrand", "random_discrand_tdisc")):
        c, e = wrong_first(stub, (0, 1))
        fm[tag] = {"errors": e, "fallback_mass": int(sum(c[a] for a in top))}
    # the cut at rank 15 falls inside a tie: also count with each other tied answer in the last slot
    tied = sorted(a for a, v in cb.items() if v == cb[top[-1]] and a not in top[:-1])
    fm["by_choice_of_tied_answer"] = {}
    for a in tied:
        alt = top[:-1] + [a]
        fm["by_choice_of_tied_answer"][a] = {tag: int(sum(wrong_first(stub, (0, 1))[0][x] for x in alt))
                                             for tag, stub in (("random", "random_e3_texpand"), ("disc", "random_disc_tdisc"), ("discrand", "random_discrand_tdisc"))}
    fm["disc_fallback_mass_range"] = sorted(v["disc"] for v in fm["by_choice_of_tied_answer"].values())
    fm["discrand_fallback_mass_range"] = sorted(v["discrand"] for v in fm["by_choice_of_tied_answer"].values())
    fm["disc_mass_change_range"] = sorted(v["disc"] / v["random"] - 1 for v in fm["by_choice_of_tied_answer"].values())
    fm["discrand_mass_change_range"] = sorted(v["discrand"] / v["random"] - 1 for v in fm["by_choice_of_tied_answer"].values())
    print("tie variants:", fm["by_choice_of_tied_answer"])
    fm["disc_mass_change"] = fm["disc"]["fallback_mass"] / fm["random"]["fallback_mass"] - 1
    fm["discrand_mass_change"] = fm["discrand"]["fallback_mass"] / fm["random"]["fallback_mass"] - 1
    out["disc"]["fallback_mass"] = fm
    print("fallback mass:", {k: fm[k] for k in ("random", "disc", "discrand")}, f"disc {100 * fm['disc_mass_change']:+.1f}% discrand {100 * fm['discrand_mass_change']:+.1f}%",
          "| tie at rank 15:", fm["answers_tied_at_rank_15"], "answers with count", fm["count_at_rank_15"])

    # weight merging: recorded development sweep (the merged model is tested at the lambda chosen on dev)
    out["probe_arms"]["merge_lessons_lam0_texpand"]["dev_sweep"] = {}
    for s_ in (0, 1):
        m = read_json(RUNS / f"{Q8}__merge_lessons_lam0_texpand_seed{s_}" / "train_meta.json")["merge"]
        out["probe_arms"]["merge_lessons_lam0_texpand"]["dev_sweep"][f"seed{s_}"] = {"chosen_lambda": m["lam"], "dev_hit1_by_lambda": {str(x["lam"]): x["dev_hit1"] for x in m["dev_sweep"]}}
        print(f"merge seed {s_}: chosen lambda {m['lam']}; dev Hits@1 " + " / ".join(f"{x['lam']}: {x['dev_hit1']:.3f}" for x in m["dev_sweep"]))

    # what the probe arms add to the 3,000 training questions (bank files and train_meta.json)
    import json
    from common import ROOT
    SEL = ROOT / "results/selection_runs"
    facts = {}
    rows = [json.loads(l) for l in open(SEL / "random_path2_ti2.jsonl", encoding="utf-8") if l.strip()]
    p2 = [r for r in rows if "#lesp2" in r["qid"]]
    per = Counter(r["qid"].split("#")[0] for r in p2)
    facts["path2_ti2"] = {"rows": len(rows), "plain_qa_rows": len(rows) - len(p2), "two_hop_path_lessons": len(p2), "source_questions": len(per),
                          "max_lessons_per_source_question": max(per.values()), "atomic_lessons_in_bank": sum("#les" in r["qid"] and "#lesp2" not in r["qid"] for r in rows),
                          "max_answers_stored": max(len(r["answers"]) for r in p2), "example_prompt": p2[0]["question"]}
    for name in ("random_disc", "random_discrand"):
        rows = [json.loads(l) for l in open(SEL / f"{name}.jsonl", encoding="utf-8") if l.strip()]
        d = [r for r in rows if "#disc" in r["qid"]]
        facts[name] = {"rows": len(rows), "selection_rows": len(d), "plain_qa_rows": len(rows) - len(d), "example_prompt": d[0]["question"], "example_target": d[0]["answers"]}
    for name, stub in (("lessons", "random_lessons_texpand"), ("lessons_gaterel", "random_lessons_gaterel_texpand"), ("lessons_pre1", "random_lessons_texpand_pre1")):
        m = read_json(RUNS / f"{Q8}__{stub}_seed0" / "train_meta.json")
        facts[name] = {k: m.get(k) for k in ("n_examples", "n_rows", "n_original_rows", "n_lesson_rows", "epochs", "lesson_pre_epochs", "two_stage")}
    out["bank_facts"] = facts
    for k, v in facts.items():
        print("bank facts", k, v)

    h = hops(RUNS / f"{Q4}__random_texpand_seed0")
    h1 = [q for q, v in h.items() if v == "1"]
    for arm in ("random_fullkg_texpand", "random_fullkg26k_texpand", "random_lessonsfull_texpand"):
        ss = sorted(set(seeds_of(Q4, arm)) & set(seeds_of(Q4, "random_texpand")))
        if not ss:
            continue
        out["pilot_4b"][arm] = {"overall": con(Q4, arm, "random_texpand", ss), "hop1": con(Q4, arm, "random_texpand", ss, h1)}
        show(f"4B {arm} overall", out["pilot_4b"][arm]["overall"])
        show(f"4B {arm} hop-1", out["pilot_4b"][arm]["hop1"])
    dump("probe_arms", out)


if __name__ == "__main__":
    main()
