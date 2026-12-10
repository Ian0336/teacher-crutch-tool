"""Between-seed variability of the headline contrasts (appendix S11), from saved eval_detail.json only.

  python src/seed_var.py results/runs/seed_var.json

For every contrast: per-seed point estimate (arm seed s minus baseline seed s, same eval set),
mean, SD (ddof=1), range, and a seed-level t interval (seeds as the unit, df = n_seeds-1).
Also the ratio SD / |mean|. Nothing is retrained or re-evaluated.
"""
import json
import sys
from pathlib import Path

import numpy as np

import config
ROOT = Path(config.ROOT)
R = ROOT / "results/runs"
MQ = ROOT / "results/executor_runs"
WQ = ROOT / "results/webqsp_executor_runs"
EV = ROOT / "results/qa_evidence_evals"
T975 = {1: 12.706, 2: 4.303, 3: 3.182}


def mean_metric(d: Path, metric: str) -> float:
    recs = json.loads((d / "eval_detail.json").read_text())
    return float(np.mean([float(r[metric]) for r in recs]))


def q(model, arm, s):
    return R / f"{model}__random_{arm}_seed{s}"


Q, L = "Qwen3-8B", "Llama-3.1-8B-Instruct"
CONTRASTS = [
    # label, metric, [(arm_dir, base_dir) per seed], group
    ("split harm (Qwen, Table 2)", "hit1", [(q(Q, "split", s), q(Q, "e3_texpand", s)) for s in range(3)], "paper"),
    ("clarify harm (Qwen, Table 2)", "hit1", [(q(Q, "clarify_tclarify", s), q(Q, "tall", s)) for s in range(3)], "paper"),
    ("lessonsfull gain (Qwen, Table 4)", "hit1", [(q(Q, "lessonsfull_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "paper"),
    ("lessons gain, budget-matched (Qwen, Table 4)", "hit1", [(q(Q, "lessons_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "paper"),
    ("fullkg gain (Qwen, Table 4)", "hit1", [(q(Q, "fullkg_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "paper"),
    ("split harm (Llama)", "hit1", [(q(L, "split", s), q(L, "texpand", s)) for s in range(2)], "paper"),
    ("clarify harm (Llama)", "hit1", [(q(L, "clarify_tclarify", s), q(L, "tall", s)) for s in range(2)], "paper"),
    ("lessonsfull gain (Llama)", "hit1", [(q(L, "lessonsfull_texpand", s), q(L, "texpand", s)) for s in range(2)], "paper"),
    ("fullkg gain (Llama)", "hit1", [(q(L, "fullkg_texpand", s), q(L, "texpand", s)) for s in range(2)], "paper"),
    ("B-C MetaQA verifier (Table 3)", "f1", [(MQ / f"twin_trainEV_testNOEV_seed{s}", MQ / f"twin_trainNOEV_testNOEV_seed{s}") for s in range(2)], "paper"),
    ("A-D MetaQA verifier (Table 3)", "f1", [(MQ / f"twin_trainEV_testEV_seed{s}", MQ / f"twin_trainNOEV_testEV_seed{s}") for s in range(2)], "paper"),
    ("B-C WebQSP verifier (Table 3)", "f1", [(WQ / f"wq_twin_trainEV_testNOEV_seed{s}", WQ / f"wq_twin_trainNOEV_testNOEV_seed{s}") for s in range(2)], "paper"),
    ("A-D WebQSP verifier (Table 3)", "f1", [(WQ / f"wq_twin_trainEV_testEV_seed{s}", WQ / f"wq_twin_trainNOEV_testEV_seed{s}") for s in range(2)], "paper"),
    ("B-C MetaQA verifier (Llama, post-sub)", "f1", [(MQ / f"llama_twin_trainEV_testNOEV_seed{s}", MQ / f"llama_twin_trainNOEV_testNOEV_seed{s}") for s in range(2)], "post"),
    ("A-D MetaQA verifier (Llama, post-sub)", "f1", [(MQ / f"llama_twin_trainEV_testEV_seed{s}", MQ / f"llama_twin_trainNOEV_testEV_seed{s}") for s in range(2)], "post"),
    ("gen B-C closed-book (post-sub)", "hit1", [(q(Q, "qaev_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "post"),
    ("gen A-D with evidence (post-sub)", "hit1", [(EV / f"Qwen3-8B__random_qaev_texpand_seed{s}__ev20_in320", EV / f"Qwen3-8B__random_e3_texpand_seed{s}__ev20_in320") for s in range(3)], "post"),
    ("gen Mcb-C closed-book (post-sub)", "hit1", [(q(Q, "qamix_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "post"),
    ("gen Mev-A with evidence (post-sub)", "hit1", [(EV / f"Qwen3-8B__random_qamix_texpand_seed{s}__ev20_in320", EV / f"Qwen3-8B__random_qaev_texpand_seed{s}__ev20_in320") for s in range(3)], "post"),
    ("gen Bbad-C closed-book (post-sub, bank v1)", "hit1", [(q(Q, "qaevbad_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "post"),
    ("gen Bbad2-C closed-book (post-sub, bank v2)", "hit1", [(q(Q, "qaevbad2_texpand", s), q(Q, "e3_texpand", s)) for s in range(3)], "post"),
]


def main():
    out = []
    print(f"{'contrast':44s} {'per-seed':30s} {'mean':>8s} {'SD':>7s} {'SD/|m|':>7s} {'t-CI (seeds as unit)':>24s} sign")
    for label, metric, pairs, grp in CONTRASTS:
        for a, b in pairs:
            for d in (a, b):
                if not (d / "eval_detail.json").exists():
                    print("MISSING", d); sys.exit(1)
        ds = np.array([mean_metric(a, metric) - mean_metric(b, metric) for a, b in pairs])
        n = len(ds); m = ds.mean(); sd = ds.std(ddof=1); hw = T975[n - 1] * sd / np.sqrt(n)
        same = bool(np.all(np.sign(ds) == np.sign(m)))
        row = {"label": label, "metric": metric, "group": grp, "per_seed": [round(float(x), 4) for x in ds],
               "mean": round(float(m), 4), "sd": round(float(sd), 4), "range": round(float(ds.max() - ds.min()), 4),
               "sd_over_abs_mean": round(float(sd / abs(m)), 3) if m else None,
               "t_ci95": [round(float(m - hw), 4), round(float(m + hw), 4)], "t_excludes_zero": bool((m - hw) * (m + hw) > 0),
               "same_sign_all_seeds": same, "n_seeds": n}
        out.append(row)
        print(f"{label:44s} {str(row['per_seed']):30s} {m:+8.4f} {sd:7.4f} {row['sd_over_abs_mean']!s:>7s} "
              f"[{m - hw:+.4f},{m + hw:+.4f}]{'*' if row['t_excludes_zero'] else ' '} {'same' if same else 'MIXED'}")
    qwen3 = [r for r in out if r["n_seeds"] == 3]
    print("\n3-seed contrasts: SD range", min(r["sd"] for r in qwen3), "-", max(r["sd"] for r in qwen3),
          "; seed-level t excludes 0 for", sum(r["t_excludes_zero"] for r in qwen3), "of", len(qwen3))
    two = [r for r in out if r["n_seeds"] == 2]
    print("2-seed contrasts: same sign in both seeds for", sum(r["same_sign_all_seeds"] for r in two), "of", len(two),
          "; |seed diff| max", max(r["range"] for r in two))
    Path(sys.argv[1] if len(sys.argv) > 1 else "seed_var.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
