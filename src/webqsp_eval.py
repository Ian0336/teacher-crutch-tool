"""Stage 5 (WebQSP eval) — accuracy on the FULL test split, grouped by
answer-set-cardinality bucket (records' `hop` field carries the bucket label,
so evaluate_records' by_hop grouping IS the cardinality-bucket report).

Reuses eval_metaqa's model/generate/score core with the generic (KQA Pro)
prompt. Writes eval.json + eval_detail.json (into the run dir for adapters).

  zero-shot:  python src/webqsp_eval.py --model Qwen/Qwen3-8B
  adapter:    python src/webqsp_eval.py --run <run_dir> --model Qwen/Qwen3-8B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config
from eval_metaqa import (KQAPRO_CAUSAL_USER, KQAPRO_SEQ2SEQ_TEMPLATE,
                         evaluate_records, load_model_tokenizer)
from webqsp_load import load_qa


def eval_set() -> list[dict]:
    recs = load_qa("test")
    for r in recs:
        r["hop"] = r["ncard"]                 # group label = cardinality bucket
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="trained adapter dir (under results/webqsp_runs)")
    ap.add_argument("--model", default=config.SMALL_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    config.webqsp_ensure_dirs()

    if args.run:
        model, tok = load_model_tokenizer(args.run, base_for_adapter=args.model,
                                          load_4bit=args.load_4bit)
        out_dir = Path(args.run)
        tag = args.tag or out_dir.name
    else:
        model, tok = load_model_tokenizer(args.model, load_4bit=args.load_4bit)
        tag = args.tag or f"zeroshot_{args.model.split('/')[-1]}"
        out_dir = config.WEBQSP_RUNS_DIR

    recs = eval_set()
    print(f"[webqsp-eval] {tag}: {len(recs)} test questions", file=sys.stderr)
    res, detail = evaluate_records(model, tok, recs, batch_size=args.batch_size,
                                   causal_user=KQAPRO_CAUSAL_USER,
                                   seq2seq_tmpl=KQAPRO_SEQ2SEQ_TEMPLATE,
                                   max_new_tokens=args.max_new_tokens)
    if args.run:
        (out_dir / "eval.json").write_text(json.dumps({"tag": tag, "metrics": res}, indent=2),
                                           encoding="utf-8")
        (out_dir / "eval_detail.json").write_text(json.dumps(detail), encoding="utf-8")
    else:
        (out_dir / f"eval_{tag}.json").write_text(json.dumps({"tag": tag, "metrics": res}, indent=2),
                                                  encoding="utf-8")
        (out_dir / f"eval_{tag}_detail.json").write_text(json.dumps(detail), encoding="utf-8")
    print(f"\n=== WebQSP {tag} ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
