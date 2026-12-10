"""Path-verifier factorial (Table 3) and its controls, from saved evaluations only.

Cells: A = trained with evidence, tested with evidence; B = trained with, tested without;
C = neither; D = trained without, tested with. Score = per-question set-F1 of the accepted
candidates against the gold set, macro-averaged over questions; two training seeds are
averaged per question before pairing. 95% percentile bootstrap, 10,000 resamples.

Sections
  1. Table 3 cells and contrasts on the submitted runs (MetaQA, WebQSP).
  2. Same-candidate references: accept-all, MetaQA top-path executor, WebQSP gold-candidate share.
  3. MetaQA fallback (top-path candidates returned when nothing is accepted): trigger rates per
     cell and the same 2x2 with fallback questions scored as an empty prediction.
  4. Llama-3.1-8B-Instruct verifier 2x2 on MetaQA (post-submission).
  5. 30% path masking (mask seed 0, run directly) on both datasets.
  6. Mismatched (shuffled) paths on both datasets, incl. the extra loss of the evidence-trained
     verifier over the evidence-naive one.
  7. Evaluation settings as recorded in eval.json (threshold, fallback rule, candidate caps).

  python analysis/verifier_tables.py
"""
from __future__ import annotations

import numpy as np

from common import MQ, ROOT, WQ, contrast, detail, dump, fmt, mean_of, per_q, read_json, rel

CELLS = {"A": "trainEV_testEV", "B": "trainEV_testNOEV", "C": "trainNOEV_testNOEV", "D": "trainNOEV_testEV"}
SEEDS = (0, 1)
PAIRS = [("B-C", "B", "C"), ("A-D", "A", "D"), ("D-C", "D", "C"), ("A-B", "A", "B"), ("A-C", "A", "C")]
empty_if_fallback = lambda r: 0.0 if r["fallback_fired"] else r["f1"]


def two_by_two(F: dict[str, dict[str, float]]) -> dict:
    qs = sorted(F["A"])
    out = {"cells": {k: mean_of(F[k], qs) for k in "ABCD"}, "contrasts": {}}
    for name, x, y in PAIRS:
        out["contrasts"][name] = contrast(F[x], F[y])
    inter_a = {q: F["A"][q] - F["D"][q] for q in qs}
    inter_b = {q: F["B"][q] - F["C"][q] for q in qs}
    out["contrasts"]["interaction"] = contrast(inter_a, inter_b)
    return out


def show(title: str, t: dict) -> None:
    print(f"== {title}: " + " ".join(f"{k} {v:.4f}" for k, v in t["cells"].items()))
    for name, c in t["contrasts"].items():
        print(f"   {name:12s} {fmt(c)}")


def fallback_rate(dirs) -> float:
    return float(np.mean([np.mean([bool(r["fallback_fired"]) for r in detail(d)]) for d in dirs]))


def main() -> None:
    out = {}

    # ---- 1. Table 3 on the submitted runs --------------------------------------------------
    mq = {k: [MQ / f"twin_{c}_seed{s}" for s in SEEDS] for k, c in CELLS.items()}
    wq = {k: [WQ / f"wq_twin_{c}_seed{s}" for s in SEEDS] for k, c in CELLS.items()}
    out["table3_metaqa"] = two_by_two({k: per_q(v, "f1") for k, v in mq.items()})
    out["table3_webqsp"] = two_by_two({k: per_q(v, "f1") for k, v in wq.items()})
    show("Table 3 MetaQA (submitted runs)", out["table3_metaqa"])
    show("Table 3 WebQSP (submitted runs)", out["table3_webqsp"])
    out["table3_metaqa"]["per_seed_cells"] = {k: [float(np.mean([r["f1"] for r in detail(d)])) for d in v] for k, v in mq.items()}
    out["table3_webqsp"]["per_seed_cells"] = {k: [float(np.mean([r["f1"] for r in detail(d)])) for d in v] for k, v in wq.items()}

    # ---- 2. same-candidate references ------------------------------------------------------
    ref = {}
    acc_all = ROOT / "results/executor_runs/template_top3_cap64_n600"
    top1 = ROOT / "results/executor_runs/template_top1_cap64_n600"
    wq_all = ROOT / "results/webqsp_executor_runs/test_h2_dir_unfiltered"
    ref["metaqa_accept_all_f1"] = read_json(acc_all / "eval.json")["metrics"]["overall"]["f1"]
    ref["metaqa_top_path_executor_f1"] = read_json(top1 / "eval.json")["metrics"]["overall"]["f1"]
    ref["webqsp_accept_all_f1"] = read_json(wq_all / "eval.json")["metrics"]["overall"]["f1"]
    # the references must be on the same candidate sets as the verifier cells
    a_det = {r["qid"]: r for r in detail(mq["A"][0])}
    same_mq = all(a_det[r["qid"]]["n_candidates"] == r["n_candidates"]
                  and [c.get("candidate") for c in a_det[r["qid"]]["candidate_preview"]] == [c.get("candidate") for c in r["candidate_preview"]]
                  for r in detail(acc_all))
    w_det = {r["qid"]: r for r in detail(wq["A"][0])}
    wq_rows = detail(wq_all)
    same_wq = all(w_det[r["qid"]]["n_candidates"] == r["n_candidates"] for r in wq_rows)
    ref["metaqa_reference_same_candidates"] = bool(same_mq)
    ref["webqsp_reference_same_candidates"] = bool(same_wq)
    ref["webqsp_n"] = len(wq_rows)
    ref["webqsp_no_gold_candidate"] = int(sum(1 for r in wq_rows if r["answer_coverage"] == 0))
    ref["webqsp_no_gold_candidate_share"] = ref["webqsp_no_gold_candidate"] / len(wq_rows)
    ref["metaqa_A_minus_top_path_executor"] = out["table3_metaqa"]["cells"]["A"] - ref["metaqa_top_path_executor_f1"]
    out["references"] = ref
    print("== references:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ref.items()})

    # ---- 3. MetaQA fallback ----------------------------------------------------------------
    rs = {k: [MQ / f"twin_{c}_seed{s}_rescore" for s in SEEDS] for k, c in CELLS.items()}
    # the re-scored cells must reproduce the submitted per-question F1 exactly
    max_dev = 0.0
    for k in CELLS:
        for d_sub, d_rs in zip(mq[k], rs[k]):
            a = {r["qid"]: r["f1"] for r in detail(d_sub)}
            max_dev = max(max_dev, max(abs(a[r["qid"]] - r["f1"]) for r in detail(d_rs)))
    fb = {"rescore_max_abs_dev_from_submitted_f1": max_dev,
          "fallback_rate": {k: fallback_rate(v) for k, v in rs.items()},
          "fallback_rate_per_seed": {k: [float(np.mean([bool(r["fallback_fired"]) for r in detail(d)])) for d in v] for k, v in rs.items()},
          "scored_empty": two_by_two({k: per_q(v, transform=empty_if_fallback) for k, v in rs.items()}),
          "with_fallback": two_by_two({k: per_q(v, "f1") for k, v in rs.items()})}
    # ordering per seed under fallback-scored-empty
    fb["scored_empty_per_seed"] = {k: [float(np.mean([empty_if_fallback(r) for r in detail(d)])) for d in v] for k, v in rs.items()}
    out["metaqa_fallback"] = fb
    print(f"== MetaQA fallback: max |rescore - submitted| per-question F1 = {max_dev:.2e}; rates "
          + " ".join(f"{k} {v:.4f}" for k, v in fb["fallback_rate"].items()))
    show("MetaQA, fallback scored empty", fb["scored_empty"])
    print("   per seed:", {k: [round(x, 4) for x in v] for k, v in fb["scored_empty_per_seed"].items()})

    # ---- 4. Llama verifier (MetaQA) ---------------------------------------------------------
    ll = {k: [MQ / f"llama_twin_{c}_seed{s}" for s in SEEDS] for k, c in CELLS.items()}
    out["llama_metaqa"] = two_by_two({k: per_q(v, "f1") for k, v in ll.items()})
    out["llama_metaqa"]["per_seed_cells"] = {k: [float(np.mean([r["f1"] for r in detail(d)])) for d in v] for k, v in ll.items()}
    out["llama_metaqa"]["fallback_rate"] = {k: fallback_rate(v) for k, v in ll.items()}
    out["llama_metaqa_scored_empty"] = two_by_two({k: per_q(v, transform=empty_if_fallback) for k, v in ll.items()})
    out["llama_metaqa"]["base_model_recorded"] = sorted({read_json(d / "eval.json")["meta"].get("base_model") for v in ll.values() for d in v})
    show("Llama-3.1-8B-Instruct verifier, MetaQA", out["llama_metaqa"])
    print("   per seed:", {k: [round(x, 4) for x in v] for k, v in out["llama_metaqa"]["per_seed_cells"].items()},
          "| fallback", {k: round(v, 3) for k, v in out["llama_metaqa"]["fallback_rate"].items()})
    show("Llama verifier, fallback scored empty", out["llama_metaqa_scored_empty"])

    # ---- 5. 30% path masking (mask seed 0, direct runs) -------------------------------------
    mask = {}
    for ds, base, pre, cells, modes in (("metaqa", MQ, "twin_", rs, ("with", "empty")), ("webqsp", WQ, "wq_twin_", wq, ("with",))):
        for mode in modes:
            tr = (lambda r: r["f1"]) if mode == "with" else empty_if_fallback
            F = {k: per_q(v, transform=tr) for k, v in cells.items()}
            for trn, hi, lo in (("EV", "A", "B"), ("NOEV", "D", "C")):
                dirs = [base / f"{pre}train{trn}_testMASK30_m0_seed{s}" for s in SEEDS]
                M = per_q(dirs, transform=tr)
                span = mean_of(F[hi]) - mean_of(F[lo])
                rec = {"f1": mean_of(M), "hi_cell": hi, "lo_cell": lo, "hi": mean_of(F[hi]), "lo": mean_of(F[lo]),
                       "vs_hi": contrast(M, F[hi]), "vs_lo": contrast(M, F[lo]),
                       "retained_fraction_of_gap": (mean_of(M) - mean_of(F[lo])) / span if span else None,
                       "masked_candidate_fraction": float(np.mean([read_json(d / "eval.json")["meta"]["masked_candidate_fraction"] for d in dirs])),
                       "questions_all_masked": [read_json(d / "eval.json")["meta"]["questions_all_masked"] for d in dirs]}
                mask[f"{ds}_{mode}_{trn}"] = rec
                print(f"== mask30 {ds} ({mode} fallback) train{trn}: F1 {rec['f1']:.4f} | {hi} {rec['hi']:.4f} {lo} {rec['lo']:.4f} | "
                      f"vs {hi} {fmt(rec['vs_hi'])} | retained fraction of {hi}-{lo}: {rec['retained_fraction_of_gap']:.3f} | "
                      f"masked cand. {rec['masked_candidate_fraction']:.3f}")
    out["mask30"] = mask

    # ---- 6. mismatched paths ---------------------------------------------------------------
    shuf = {}
    for mode in ("with", "empty"):
        tr = (lambda r: r["f1"]) if mode == "with" else empty_if_fallback
        F = {k: per_q(v, transform=tr) for k, v in rs.items()}
        for trn, hi, lo in (("EV", "A", "B"), ("NOEV", "D", "C")):
            dirs = [MQ / f"twin_train{trn}_testSHUF_seed{s}" for s in SEEDS]
            S = per_q(dirs, transform=tr)
            shuf[f"metaqa_{mode}_{trn}"] = {"f1": mean_of(S), "hi_cell": hi, "hi": mean_of(F[hi]), "lo_cell": lo, "lo": mean_of(F[lo]),
                                            "vs_hi": contrast(S, F[hi]), "vs_lo": contrast(S, F[lo]),
                                            "fallback_rate": fallback_rate(dirs),
                                            "mean_accepted": float(np.mean([r["n_accepted"] for d in dirs for r in detail(d) if r["n_accepted"] is not None])),
                                            "mean_candidates": float(np.mean([r["n_candidates"] for d in dirs for r in detail(d)]))}
            r_ = shuf[f"metaqa_{mode}_{trn}"]
            print(f"== shuffled MetaQA ({mode} fallback) train{trn}: F1 {r_['f1']:.4f} | {hi} {r_['hi']:.4f} {lo} {r_['lo']:.4f} | "
                  f"vs {lo} {fmt(r_['vs_lo'])} | fallback rate {r_['fallback_rate']:.4f}")
    # extra loss of the evidence-trained verifier over the evidence-naive one: (S_EV - A) - (S_NOEV - D)
    Fe = {k: per_q(v, transform=empty_if_fallback) for k, v in rs.items()}
    Se = {trn: per_q([MQ / f"twin_train{trn}_testSHUF_seed{s}" for s in SEEDS], transform=empty_if_fallback) for trn in ("EV", "NOEV")}
    qs = sorted(Fe["A"])
    shuf["metaqa_empty_extra_loss_EV_over_NOEV"] = contrast({q: Se["EV"][q] - Fe["A"][q] for q in qs}, {q: Se["NOEV"][q] - Fe["D"][q] for q in qs})
    print(f"== shuffled MetaQA (empty fallback) extra loss EV over NOEV: {fmt(shuf['metaqa_empty_extra_loss_EV_over_NOEV'])}")
    Fw = {k: per_q(v, "f1") for k, v in wq.items()}
    for tag in ("SHUF", "SHUFM"):
        for trn, hi, lo in (("EV", "A", "B"), ("NOEV", "D", "C")):
            dirs = [WQ / f"wq_twin_train{trn}_test{tag}_seed{s}" for s in SEEDS]
            S = per_q(dirs, "f1")
            shuf[f"webqsp_{tag}_{trn}"] = {"f1": mean_of(S), "hi_cell": hi, "hi": mean_of(Fw[hi]), "lo_cell": lo, "lo": mean_of(Fw[lo]),
                                           "vs_hi": contrast(S, Fw[hi]), "vs_lo": contrast(S, Fw[lo])}
            r_ = shuf[f"webqsp_{tag}_{trn}"]
            print(f"== shuffled WebQSP {tag:5s} train{trn}: F1 {r_['f1']:.4f} | {hi} {r_['hi']:.4f} {lo} {r_['lo']:.4f} | vs {lo} {fmt(r_['vs_lo'])}")
    for tag in ("SHUF", "SHUFM"):
        Sw = {trn: per_q([WQ / f"wq_twin_train{trn}_test{tag}_seed{s}" for s in SEEDS], "f1") for trn in ("EV", "NOEV")}
        qs = sorted(Fw["A"])
        shuf[f"webqsp_{tag}_extra_loss_EV_over_NOEV"] = contrast({q: Sw["EV"][q] - Fw["A"][q] for q in qs}, {q: Sw["NOEV"][q] - Fw["D"][q] for q in qs})
        print(f"== shuffled WebQSP {tag} extra loss EV over NOEV: {fmt(shuf[f'webqsp_{tag}_extra_loss_EV_over_NOEV'])}")
    out["shuffled"] = shuf

    # ---- 7. recorded evaluation settings (from eval.json meta) ------------------------------
    m_mq = read_json(MQ / "twin_trainEV_testEV_seed0_dump" / "eval.json")["meta"]
    m_wq = read_json(WQ / "wq_twin_trainEV_testEV_seed0_dump" / "eval.json")["meta"]
    m_sub = read_json(mq["A"][0] / "eval.json")["meta"]
    out["settings"] = {
        "metaqa": {k: m_mq.get(k) for k in ("verifier_mode", "score_threshold", "verifier_fallback", "top_k_paths", "candidate_cap_per_path", "n_per_hop", "max_pred_answers")},
        "webqsp": {k: m_wq.get(k) for k in ("verifier_mode", "score_threshold", "verifier_fallback", "candidate_cap", "max_hops", "split")},
        "metaqa_submitted_run": {k: m_sub.get(k) for k in ("verifier_mode", "score_threshold", "top_k_paths", "candidate_cap_per_path")},
        "note": "the *_dump runs (2026-10-26) record the fallback rule explicitly and replay to the submitted F1 exactly (see mask_composed.py)"}
    print("== settings:", out["settings"])

    p = dump("verifier", out)
    print(f"\n[wrote] {rel(p)}")


if __name__ == "__main__":
    main()
