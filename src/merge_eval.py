"""Modular lessons (the `merge_lessons` arm of appendix S9) — weight-space composition of a TASK
adapter (trained on originals) and a KNOWLEDGE adapter (trained on lessons
only), with NO joint training: the measured mixture-dilution tax (uncovered
erosion) is removed by construction.

STANDALONE script — touches nothing in the existing pipeline. The merged model
is evaluated on TEST at a single λ chosen on DEV (no test-time tuning), and the
result is written as a normal-looking run dir (train_meta.json + eval.json +
eval_detail.json), so compare.py / stats.py / bucket tooling work unchanged.
λ grid includes 0 (= task adapter alone) as a built-in sanity anchor.

  # MetaQA (both adapters already exist -> zero training)
  python src/merge_eval.py --dataset metaqa --model Qwen/Qwen3-8B \
      --task-dir results/runs/Qwen3-8B__random_e3_texpand_seed0 \
      --know-dir results/runs/Qwen3-8B__random_lessons_only_texpand_seed0 \
      --run-name merge_lessons --seed 0

  # WebQSP (train the lessons-only knowledge adapter first)
  python src/merge_eval.py --dataset webqsp --model Qwen/Qwen3-8B \
      --task-dir results/webqsp_runs/Qwen3-8B__random_texpand_seed0 \
      --know-dir results/webqsp_runs/Qwen3-8B__random_lessons_only_texpand_seed0 \
      --out-root results/webqsp_runs --run-name merge_lessons --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import config
from eval_metaqa import (CAUSAL_USER, KQAPRO_CAUSAL_USER, evaluate_records,
                         load_model_tokenizer)


def metaqa_dev(n_per_hop: int, seed: int = 1) -> list[dict]:
    from load_metaqa import load_qa
    rng = random.Random(seed)
    by_hop = defaultdict(list)
    for r in load_qa("dev"):
        by_hop[r["hop"]].append(r)
    out = []
    for hop in config.HOPS:
        recs = by_hop[hop]
        rng.shuffle(recs)
        out.extend(recs[:n_per_hop])
    return out


def webqsp_dev() -> list[dict]:
    from webqsp_load import load_qa
    recs = load_qa("dev")
    for r in recs:
        r["hop"] = r["ncard"]
    return recs


def test_records(dataset: str) -> list[dict]:
    if dataset == "metaqa":
        from eval_metaqa import sample_eval_set
        return sample_eval_set(600, seed=0)          # identical to all prior runs
    from webqsp_eval import eval_set
    return eval_set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["metaqa", "webqsp"], required=True)
    ap.add_argument("--model", default=config.SMALL_MODEL)
    ap.add_argument("--task-dir", required=True, help="task adapter (originals run)")
    ap.add_argument("--know-dir", required=True, help="knowledge adapter (lessons-only run)")
    ap.add_argument("--lams", default="0,0.3,0.5,0.7,1.0",
                    help="λ grid for the knowledge adapter (task fixed at 1.0); chosen on DEV")
    ap.add_argument("--dev-per-hop", type=int, default=200, help="metaqa dev sample per hop")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--run-name", default="merge_lessons")
    ap.add_argument("--seed", type=int, default=0, help="bookkeeping seed (pairs adapter seeds)")
    ap.add_argument("--out-root", default=None, help="default: results/runs")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lams = [float(x) for x in args.lams.split(",")]
    user_tmpl = CAUSAL_USER if args.dataset == "metaqa" else KQAPRO_CAUSAL_USER
    dev = (metaqa_dev(args.dev_per_hop) if args.dataset == "metaqa" else webqsp_dev())
    test = test_records(args.dataset)
    print(f"[merge] dev={len(dev)} test={len(test)} | λ grid {lams}", file=sys.stderr)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    base.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    pm = PeftModel.from_pretrained(base, args.task_dir, adapter_name="task")
    pm.load_adapter(args.know_dir, adapter_name="know")

    def use(lam: float) -> str:
        if lam == 0.0:
            pm.set_adapter("task")
            return "task"
        name = f"m{lam:g}".replace(".", "p")
        if name not in pm.peft_config:
            pm.add_weighted_adapter(["task", "know"], [1.0, lam], adapter_name=name,
                                    combination_type="linear")
        pm.set_adapter(name)
        return name

    # ---- λ sweep on DEV (test untouched) ----
    sweep = []
    for lam in lams:
        use(lam)
        pm.eval()
        res, _ = evaluate_records(pm, tok, dev, batch_size=args.batch_size,
                                  causal_user=user_tmpl)
        h = res["overall"]["hit1"]
        sweep.append({"lam": lam, "dev_hit1": h, "dev_prec": res["overall"]["prec"]})
        print(f"[merge] dev λ={lam:g}: hit1 {h:.4f} prec {res['overall']['prec']:.4f}",
              file=sys.stderr)
    best = max(sweep, key=lambda s: s["dev_hit1"])
    print(f"[merge] chosen λ={best['lam']:g} (dev hit1 {best['dev_hit1']:.4f})", file=sys.stderr)

    # ---- full TEST eval at the chosen λ only ----
    use(best["lam"])
    pm.eval()
    res, detail = evaluate_records(pm, tok, test, batch_size=args.batch_size,
                                   causal_user=user_tmpl)

    model_short = args.model.split("/")[-1]
    policy = f"{args.run_name}_lam{best['lam']:g}"
    tag = f"{model_short}__{policy}_texpand_seed{args.seed}"
    out_root = Path(args.out_root) if args.out_root else config.RUNS_DIR
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps({"tag": tag, "metrics": res}, indent=2),
                                       encoding="utf-8")
    (out_dir / "eval_detail.json").write_text(json.dumps(detail), encoding="utf-8")
    (out_dir / "train_meta.json").write_text(json.dumps(
        {"tag": tag, "policy": policy, "target": "expand", "model": args.model,
         "arch": "causal", "n_examples": 0, "n_rows": 0, "max_examples": None,
         "epochs": 0.0, "lr": 0.0, "lr_explicit": False, "seed": args.seed,
         "merge": {"task_dir": args.task_dir, "know_dir": args.know_dir,
                   "lam": best["lam"], "dev_sweep": sweep}}, indent=2), encoding="utf-8")
    print(f"\n=== merged test ({tag}) ===")
    print(json.dumps(res["overall"], indent=2))
    print(f"[merge] wrote {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
