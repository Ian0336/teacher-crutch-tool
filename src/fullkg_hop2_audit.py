"""Full-KG multi-hop audit — descriptive statistics for the 2-hop (or 3-hop) gain.

The plan for the full-KG run said that a significant 2-hop gain should be audited.
Two generation-free statistics are computed. Neither identifies the mechanism of the gain
(gold-answer degree conflates pretraining popularity with lesson exposure; see the paper):

  A) COVERAGE STRATA — stratify eval multi-hop questions by fullkg26k's own
     both/one/none edge-taught status, and report the gain per stratum.
  B) DEGREE SPLIT — median KG degree of gold answers for newly-correct
     (base wrong -> fullkg right) vs still-wrong questions.

  python src/fullkg_hop2_audit.py --model Qwen3-4B            # Qwen3-4B pilot
  python src/fullkg_hop2_audit.py --model Qwen3-8B            # Qwen3-8B (vs random_e3)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import config
from eval_metaqa import sample_eval_set
from load_metaqa import load_graph
from metaqa_composition import load_jsonl
from metaqa_fullkg_lessons import taught_keys_of_bank
from taught_edges import boot, label_2hop, make_kg_helpers

BASE_STUB = {"Qwen3-4B": "random_texpand_seed",       # 4B: 3-epoch era, plain expand
             "Qwen3-8B": "random_e3_texpand_seed"}    # 8B: epoch-matched baseline (trap!)


def load_arm(runs_dir: Path, model: str, stub: str, seeds=(0, 1, 2)):
    per = []
    for sd in seeds:
        f = runs_dir / f"{model}__{stub}{sd}" / "eval_detail.json"
        if f.exists():
            per.append({d["qid"]: d["hit1"] for d in json.loads(f.read_text())})
    if not per:
        return None, 0
    qids = set.intersection(*[set(p) for p in per])
    return {q: float(np.mean([p[q] for p in per])) for q in qids}, len(per)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-4B",
                    help="run-dir model prefix (e.g. Qwen3-8B, Llama-3.1-8B-Instruct)")
    ap.add_argument("--base-stub", default=None,
                    help="baseline run stub (default: per-model table for Qwen; REQUIRED "
                         "for other families, e.g. random_texpand_seed)")
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--hop", type=int, default=2, choices=[2, 3],
                    help="which multi-hop stratum to audit (strata analysis is 2-hop only)")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)

    base_stub = args.base_stub or BASE_STUB.get(args.model)
    if base_stub is None:
        raise SystemExit(f"unknown model {args.model}: pass --base-stub (e.g. random_texpand_seed)")
    base, nb = load_arm(runs_dir, args.model, base_stub)
    full, nf = load_arm(runs_dir, args.model, "random_fullkg_texpand_seed")
    kg26, n26 = load_arm(runs_dir, args.model, "random_fullkg26k_texpand_seed")
    if base is None or full is None:
        raise SystemExit(f"missing baseline or fullkg runs for {args.model}")
    print(f"[audit] {args.model}: base seeds={nb} fullkg seeds={nf} "
          f"fullkg26k seeds={n26} | hop={args.hop}")

    g = load_graph()
    recs = {r["qid"]: r for r in sample_eval_set(600, seed=0)
            if int(r.get("hop", 0)) == args.hop}
    rng = np.random.default_rng(0)

    # A) coverage strata (2-hop only; needs the partial bank's taught keys)
    if args.hop == 2 and kg26 is not None:
        is_movie, edges_from = make_kg_helpers(g)
        keys26 = taught_keys_of_bank(load_jsonl(config.SELECTION_DIR / "random_fullkg26k.jsonl"))
        strata: dict[str, list] = {}
        for q, r in recs.items():
            strata.setdefault(label_2hop(r, edges_from, keys26), []).append(q)
        print("\n=== A) 2-hop Δhit1 by fullkg26k's OWN both/one/none coverage strata ===")
        for arm_name, arm in (("fullkg26k", kg26), ("fullkg   ", full)):
            for s in ("both", "one", "none"):
                m, lo, hi, n = boot(arm, base, strata.get(s, []), rng)
                sig = "✓" if lo > 0 or hi < 0 else " "
                print(f"  {arm_name} {s:5s} (n={n:3d}): {m:+.4f} [{lo:+.4f},{hi:+.4f}] {sig}")

    # B) degree split of newly-correct golds
    def med_gold_deg(qs):
        ds = [float(np.median([g.degree(a) for a in recs[q]["answers"] if a in g]))
              for q in qs if any(a in g for a in recs[q]["answers"])]
        return (float(np.median(ds)) if ds else float("nan")), len(ds)

    groups = {
        "newly-correct": [q for q in recs if base.get(q, 0) < 0.5 and full.get(q, 0) >= 0.5],
        "still-wrong":   [q for q in recs if base.get(q, 0) < 0.5 and full.get(q, 0) < 0.5],
        "stayed-right":  [q for q in recs if base.get(q, 0) >= 0.5 and full.get(q, 0) >= 0.5],
    }
    print(f"\n=== B) hop-{args.hop} gold-answer KG degree by outcome flip (fullkg vs base) ===")
    for name, qs in groups.items():
        m, n = med_gold_deg(qs)
        print(f"  {name:14s} n={n:3d}  median gold KG degree = {m:.0f}")


if __name__ == "__main__":
    main()
