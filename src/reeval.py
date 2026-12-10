"""Re-evaluate saved LoRA adapters with the CURRENT metric code — no retraining.

Runs trained before prec/rec/any_hit + per-question detail existed only stored
hit1/f1 in eval.json. This loads the base model ONCE, swaps each saved adapter
onto it, re-runs inference, and rewrites:
  results/runs/<run>/eval.json         (now hit1/any_hit/prec/rec/f1, overall+by_hop)
  results/runs/<run>/eval_detail.json  (per-question: n_answers, pred, gold, all metrics)
After this, any future metric (answer-cardinality buckets, etc.) is a pure
re-aggregation of eval_detail.json — no re-eval, no retraining.

Causal models only (Qwen3). The eval set is sample_eval_set(seed=0) — identical to
what sft_train used, so hit1/f1 reproduce the existing numbers.

  python src/reeval.py --model Qwen/Qwen3-8B                 # all Qwen3-8B__* runs
  python src/reeval.py --model Qwen/Qwen3-8B --skip-done     # skip runs already re-eval'd
  python src/reeval.py --model Qwen/Qwen3-8B --glob 'Qwen3-8B__*_seed0'
"""
from __future__ import annotations

import argparse
import json
import sys

import config
from eval_metaqa import evaluate_records, sample_eval_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model the adapters were trained on")
    ap.add_argument("--glob", default=None, help="run-dir glob (default: <model_short>__*)")
    ap.add_argument("--n-per-hop", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-done", action="store_true",
                    help="skip runs that already have eval_detail.json")
    ap.add_argument("--max-new-tokens", type=int, default=24,
                    help="generation budget (use ~192 for clarify/rationale adapters)")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_short = args.model.split("/")[-1]
    pattern = args.glob or f"{model_short}__*"
    dirs = sorted(d for d in config.RUNS_DIR.glob(pattern)
                  if (d / "adapter_model.safetensors").exists())
    if not dirs:
        print(f"[reeval] no adapter dirs match {pattern} (did you delete adapters?)",
              file=sys.stderr)
        return

    records = sample_eval_set(args.n_per_hop, seed=0)
    print(f"[reeval] {len(dirs)} adapters | {len(records)} eval q | loading base "
          f"{args.model} once...", file=sys.stderr)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"                 # left-pad for causal generation
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    base.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    peft_model = None
    prev = None
    done = 0
    for i, d in enumerate(dirs, 1):
        if args.skip_done and (d / "eval_detail.json").exists():
            print(f"[reeval] ({i}/{len(dirs)}) skip {d.name}", file=sys.stderr)
            continue
        name = f"a{i}"                        # unique name per adapter
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, str(d), adapter_name=name)
        else:
            peft_model.load_adapter(str(d), adapter_name=name)
        peft_model.set_adapter(name)
        peft_model.eval()
        res, detail = evaluate_records(peft_model, tok, records, batch_size=args.batch_size,
                                       max_new_tokens=args.max_new_tokens)
        if prev is not None:                  # drop the previous adapter so VRAM stays flat
            try:
                peft_model.delete_adapter(prev)
            except Exception:
                pass
        prev = name
        (d / "eval.json").write_text(
            json.dumps({"tag": d.name, "metrics": res}, indent=2), encoding="utf-8")
        (d / "eval_detail.json").write_text(json.dumps(detail), encoding="utf-8")
        o = res["overall"]
        print(f"[reeval] ({i}/{len(dirs)}) {d.name}: hit1={o['hit1']:.4f} f1={o['f1']:.4f} "
              f"prec={o['prec']:.4f} rec={o['rec']:.4f} any={o['any_hit']:.4f}", file=sys.stderr)
        done += 1

    print(f"[reeval] done: re-evaluated {done} runs.", file=sys.stderr)


if __name__ == "__main__":
    main()
