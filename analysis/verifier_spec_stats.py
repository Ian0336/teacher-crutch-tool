"""Verifier specification details for appendix S3 (offline; saved evaluations, score dumps and
training banks only).

1. No-learning references on the verifier's candidate sets, under the saved scorer and with
   candidate names kept intact, and the effect of the 128-prediction cap of the evaluation
   (`--max-pred-answers`): accept-all (MetaQA, WebQSP) and the MetaQA top-path executor.
2. MetaQA fallback: per cell, the share of questions with no accepted candidate and the share
   for which the fallback returned candidates (the two differ when the top path has no candidate).
3. Training banks as built: MetaQA positives that are not executed candidates (gold answers the
   executor missed, inserted with the top path's signature) and negatives topped up from the
   answers of other questions with the same template (rows with path_rank == top_k_paths);
   WebQSP rows whose path is the literal string "gold answer annotation".

  PYTHONPATH=src python analysis/verifier_spec_stats.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter

import numpy as np

from common import MQ, ROOT, WQ, detail, dump, read_json

sys.path.insert(0, str(ROOT / "src"))
from eval_metaqa import norm, score_one  # noqa: E402

MAX_PRED = 128
CELLS = {"A": "trainEV_testEV", "B": "trainEV_testNOEV", "C": "trainNOEV_testNOEV", "D": "trainNOEV_testEV"}


def read_dump(d):
    rows = []
    with open(d / "candidate_scores.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def f1_intact(names, gold) -> float:
    p, g = {norm(x) for x in names}, {norm(x) for x in gold}
    tp = len(p & g)
    if not tp:
        return 0.0
    pr, rc = tp / len(p), tp / len(g)
    return 2 * pr * rc / (pr + rc)


def reference(rows, pick, n_questions):
    """mean set-F1 over n_questions (questions absent from the dump have no candidate: score 0)."""
    saved_cap, intact_cap, intact_all, trunc = [], [], [], 0
    for r in rows:
        names = [c["candidate"] for c in r["candidates"] if pick(c)]
        trunc += len(names) > MAX_PRED
        saved_cap.append(score_one(" | ".join(names[:MAX_PRED]), r["gold"])["f1"])
        intact_cap.append(f1_intact(names[:MAX_PRED], r["gold"]))
        intact_all.append(f1_intact(names, r["gold"]))
    z = n_questions - len(rows)
    m = lambda v: float(np.sum(v) / n_questions)
    return {"questions": n_questions, "questions_without_candidates": z, "questions_over_128_candidates": int(trunc),
            "saved_scorer_capped_128": m(saved_cap), "names_intact_capped_128": m(intact_cap), "names_intact_all_candidates": m(intact_all)}


def main() -> None:
    out = {}

    # ---- 1. references ------------------------------------------------------------------------
    mq = read_dump(MQ / "twin_trainEV_testEV_seed0_dump")
    wq = read_dump(WQ / "wq_twin_trainEV_testEV_seed0_dump")
    n_mq = len(detail(MQ / "twin_trainEV_testEV_seed0"))
    n_wq = len(detail(WQ / "wq_twin_trainEV_testEV_seed0"))
    ref = {"metaqa_accept_all": reference(mq, lambda c: True, n_mq),
           "metaqa_top_path_executor": reference(mq, lambda c: c["path_rank"] == 0, n_mq),
           "webqsp_accept_all": reference(wq, lambda c: True, n_wq)}
    ref["metaqa_accept_all"]["saved_run_f1"] = read_json(ROOT / "results/executor_runs/template_top3_cap64_n600/eval.json")["metrics"]["overall"]["f1"]
    ref["metaqa_top_path_executor"]["saved_run_f1"] = read_json(ROOT / "results/executor_runs/template_top1_cap64_n600/eval.json")["metrics"]["overall"]["f1"]
    ref["webqsp_accept_all"]["saved_run_f1"] = read_json(ROOT / "results/webqsp_executor_runs/test_h2_dir_unfiltered/eval.json")["metrics"]["overall"]["f1"]
    ref["metaqa_candidates"] = int(sum(len(r["candidates"]) for r in mq))
    ref["webqsp_candidates"] = int(sum(len(r["candidates"]) for r in wq))
    out["references"] = ref
    for k in ("metaqa_accept_all", "metaqa_top_path_executor", "webqsp_accept_all"):
        v = ref[k]
        print(f"[ref] {k:26s} saved run {v['saved_run_f1']:.4f} | recomputed, saved scorer, cap 128: {v['saved_scorer_capped_128']:.4f} | "
              f"names intact, cap 128: {v['names_intact_capped_128']:.4f} | names intact, all candidates: {v['names_intact_all_candidates']:.4f} | "
              f"questions with more than 128 candidates: {v['questions_over_128_candidates']}")

    # ---- 2. fallback quantities ----------------------------------------------------------------
    fb = {}
    for model, prefix, suffix in (("Qwen3-8B", "twin", "_rescore"), ("Llama-3.1-8B-Instruct", "llama_twin", "")):
        fb[model] = {}
        for cell, c in CELLS.items():
            none_acc, fired = [], []
            for s in (0, 1):
                rows = detail(MQ / f"{prefix}_{c}_seed{s}{suffix}")
                none_acc.append(float(np.mean([r["n_accepted"] == 0 for r in rows])))
                fired.append(float(np.mean([bool(r["fallback_fired"]) for r in rows])))
            fb[model][cell] = {"no_accepted_candidate": float(np.mean(none_acc)), "no_accepted_candidate_per_seed": none_acc,
                               "fallback_returned_candidates": float(np.mean(fired)), "fallback_returned_candidates_per_seed": fired}
        print(f"[fallback] {model}: no accepted candidate " + " / ".join(f"{100 * fb[model][c]['no_accepted_candidate']:.2f}" for c in "ABCD")
              + " % | fallback returned candidates " + " / ".join(f"{100 * fb[model][c]['fallback_returned_candidates']:.2f}" for c in "ABCD") + " %")
    out["metaqa_fallback_quantities"] = fb

    # ---- 2b. does the 128-prediction cap ever truncate a trained verifier's accepted set? --------
    cap = {}
    for name, root, prefix, suffix in (("qwen_metaqa", MQ, "twin", "_rescore"), ("llama_metaqa", MQ, "llama_twin", ""), ("qwen_webqsp", WQ, "wq_twin", "_dump")):
        mx, over, pairs = 0, 0, 0
        for cell, c in CELLS.items():
            for s in (0, 1):
                if suffix == "_dump":
                    acc = [sum(1 for x in r["candidates"] if x["score"] >= 0) for r in read_dump(root / f"{prefix}_{c}_seed{s}_dump")]
                else:
                    acc = [r["n_accepted"] for r in detail(root / f"{prefix}_{c}_seed{s}{suffix}")]
                mx, over, pairs = max(mx, max(acc)), over + sum(a > MAX_PRED for a in acc), pairs + len(acc)
        cap[name] = {"largest_accepted_set": int(mx), "question_cell_seed_triples_over_128": int(over), "triples": int(pairs)}
        print(f"[cap] {name}: largest accepted set {mx}; accepted sets over {MAX_PRED}: {over} of {pairs}")
    out["cap_128_trained_verifier"] = cap

    # ---- 3. training banks ---------------------------------------------------------------------
    bank = {}
    rows = [json.loads(l) for l in open(ROOT / "results/selection_runs/random_pathverifier.jsonl", encoding="utf-8") if l.strip()]
    noev = [json.loads(l) for l in open(ROOT / "results/selection_runs/random_pathverifier_noev.jsonl", encoding="utf-8") if l.strip()]
    meta = read_json(ROOT / "results/selection_runs/random_pathverifier.meta.json")
    top_k = meta["top_k_paths"]
    by_rank = Counter((r["label"], r["path_rank"]) for r in rows)
    same_rows = [(a["qid"], a["candidate"], a["label"]) for a in rows] == [(b["qid"], b["candidate"], b["label"]) for b in noev]
    # positives that are not executed candidates: re-run the candidate generator of the builder
    from load_metaqa import load_graph, load_name_index  # noqa: E402
    from metaqa_path_exec import candidate_items, load_template_paths, load_train_index, question_template  # noqa: E402
    g, name_index = load_graph(), load_name_index()
    train_by_qid = load_train_index()
    path_index = load_template_paths(max_paths_per_template=max(top_k, 8))
    base = [json.loads(l) for l in open(ROOT / "results/selection_runs/random.jsonl", encoding="utf-8") if l.strip()]
    executed = {}
    for r in base:
        full = train_by_qid.get(r["qid"], r)
        full = {**full, "question": r.get("question", full.get("question", "")), "answers": r.get("answers", full.get("answers", []))}
        sigs = path_index.get(question_template(full), [])[:top_k]
        items, _ = candidate_items(g, name_index, full, sigs, candidate_cap_per_path=meta["candidate_cap_per_path"], max_nodes_per_step=5000)
        executed[r["qid"]] = {norm(it["candidate"]) for it in items}
    ins_pos = sum(1 for r in rows if r["label"] == "yes" and norm(r["candidate"]) not in executed[r["qid"].split("#")[0]])
    q_ins = len({r["qid"].split("#")[0] for r in rows if r["label"] == "yes" and norm(r["candidate"]) not in executed[r["qid"].split("#")[0]]})
    neg_out = sum(1 for r in rows if r["label"] == "no" and norm(r["candidate"]) not in executed[r["qid"].split("#")[0]])
    bank["metaqa"] = {"rows": len(rows), "yes_rows": sum(r["label"] == "yes" for r in rows), "no_rows": sum(r["label"] == "no" for r in rows),
                      "source_questions": len({r["qid"].split("#")[0] for r in rows}),
                      "pos_per_question_max": meta["pos_per_q"], "neg_per_question_max": meta["neg_per_q"],
                      "negatives_topped_up_from_template_pool": int(by_rank[("no", top_k)]),
                      "questions_with_topped_up_negatives": len({r["qid"].split("#")[0] for r in rows if r["label"] == "no" and r["path_rank"] == top_k}),
                      "questions_whose_negatives_are_all_topped_up": sum(
                          1 for q, v in __import__("itertools").groupby(sorted((r["qid"].split("#")[0], r["path_rank"] == top_k) for r in rows if r["label"] == "no"), key=lambda t: t[0])
                          if all(x[1] for x in v)),
                      "negatives_not_among_executed_candidates": int(neg_out),
                      "positives_inserted_not_executed": int(ins_pos), "questions_with_inserted_positive": int(q_ins),
                      "evidence_and_noev_banks_same_rows": bool(same_rows)}
    print("[bank] MetaQA:", bank["metaqa"])
    wrows = [json.loads(l) for l in open(ROOT / "data/webqsp/selection_runs/random_execverifier.jsonl", encoding="utf-8") if l.strip()]
    wnoev = [json.loads(l) for l in open(ROOT / "data/webqsp/selection_runs/random_execverifier_noev.jsonl", encoding="utf-8") if l.strip()]
    lit = [r for r in wrows if r["candidate_path"] == "gold answer annotation"]
    bank["webqsp"] = {"rows": len(wrows), "yes_rows": sum(r["label"] == "yes" for r in wrows), "no_rows": sum(r["label"] == "no" for r in wrows),
                      "source_questions": len({r["qid"].split("#")[0] for r in wrows}),
                      "annotation_path_rows": len(lit), "annotation_path_rows_yes": sum(r["label"] == "yes" for r in lit),
                      "annotation_path_rows_no": sum(r["label"] == "no" for r in lit),
                      "annotation_path_questions": len({r["qid"].split("#")[0] for r in lit}),
                      "annotation_string_in_noev_prompts": sum("gold answer annotation" in r["question"] for r in wnoev),
                      "evidence_and_noev_banks_same_rows": [(a["qid"], a["candidate"], a["label"]) for a in wrows] == [(b["qid"], b["candidate"], b["label"]) for b in wnoev]}
    # the literal string never occurs among evaluation candidates
    bank["webqsp"]["annotation_path_in_evaluation_candidates"] = int(sum(c.get("path") == "gold answer annotation" for r in wq for c in r["candidates"]))
    print("[bank] WebQSP:", bank["webqsp"])
    out["training_banks"] = bank
    dump("verifier_spec_stats", out)


if __name__ == "__main__":
    main()
