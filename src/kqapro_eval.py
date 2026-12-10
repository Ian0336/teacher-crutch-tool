"""Stage 5 (KQA Pro eval) — accuracy on KQA val, grouped by program-length bucket.

Reuses eval_metaqa's model-load / generate / score core, with the KQA prompt.
KQA is single-answer, so Hits@1 == exact match. The records' `hop` field is
repurposed as the difficulty bucket so evaluate_records groups by it.

  zero-shot:  python src/kqapro_eval.py --model Qwen/Qwen3-8B
  adapter:    python src/kqapro_eval.py --run <run_dir> --model Qwen/Qwen3-8B
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import config
from eval_metaqa import (KQAPRO_CAUSAL_USER, KQAPRO_SEQ2SEQ_TEMPLATE,
                         evaluate_records, load_model_tokenizer)
from kqapro_align import step_bucket
from load_kqapro import load_qa, _answer_type


def sample_eval_set(n_per_diff: int = 400, seed: int = 0, entity_only: bool = False) -> list[dict]:
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in load_qa("val"):
        if entity_only and not (r.get("answer") and _answer_type(r["answer"]) == "entity"):
            continue                              # answer-type-matched: drop literal-answer val Qs
        r = dict(r)
        r["hop"] = step_bucket(r["n_steps"])      # reuse 'hop' field as the group label
        by[r["hop"]].append(r)
    out = []
    for d in config.KQAPRO_DIFFS:
        recs = by[d]; rng.shuffle(recs); out += recs[:n_per_diff]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="trained adapter dir (under KQAPRO_RUNS_DIR)")
    ap.add_argument("--model", default=config.SMALL_MODEL, help="base model")
    ap.add_argument("--n-per-diff", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--entity-only", action="store_true",
                    help="evaluate only on entity-answer val questions (answer-type-matched)")
    args = ap.parse_args()
    config.KQAPRO_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    if args.run:
        model, tok = load_model_tokenizer(args.run, base_for_adapter=args.model,
                                          load_4bit=args.load_4bit)
        out = Path(args.run) / "eval.json"; tag = Path(args.run).name
    else:
        model, tok = load_model_tokenizer(args.model, load_4bit=args.load_4bit)
        tag = args.tag or f"zeroshot_{args.model.split('/')[-1]}"
        out = config.KQAPRO_RUNS_DIR / f"eval_{tag}.json"

    recs = sample_eval_set(args.n_per_diff, seed=args.seed, entity_only=args.entity_only)
    print(f"[kqa-eval] {tag}: {len(recs)} val questions"
          f"{' (entity-only)' if args.entity_only else ''}", file=sys.stderr)
    res, _ = evaluate_records(model, tok, recs, batch_size=args.batch_size,
                              causal_user=KQAPRO_CAUSAL_USER, seq2seq_tmpl=KQAPRO_SEQ2SEQ_TEMPLATE)
    out.write_text(json.dumps({"tag": tag, "metrics": res}, indent=2), encoding="utf-8")
    print(f"\n=== KQA {tag} ===")
    print(json.dumps(res, indent=2))
    print(f"[kqa-eval] wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
