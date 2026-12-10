"""Probe the base model's knowledge of the atomic lessons (zero-shot),
report HEADROOM, and emit the
TARGETED subset (originals + only the lessons the model FAILS).

A lesson is "known" if the zero-shot model's first prediction hits ANY valid
answer of the lesson (full valid set stored by augment --mode lessons, so
answering a different-but-valid entity is not mistaken for a knowledge gap).

  python src/probe_lessons.py --model Qwen/Qwen3-8B \
      --subset results/selection_runs/random_lessons.jsonl
  -> prints headroom (overall + per relation)
  -> writes results/selection_runs/random_lessons_hard.jsonl  (originals + failed lessons)
  -> writes results/selection_runs/random_lessons_probe.json  (per-lesson hit1)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import config
from eval_metaqa import (CAUSAL_USER, KQAPRO_CAUSAL_USER, evaluate_records,
                         load_model_tokenizer)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=str(config.SELECTION_DIR / "random_lessons.jsonl"))
    ap.add_argument("--model", default=config.SMALL_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--prompt", choices=["metaqa", "kqapro"], default="metaqa",
                    help="kqapro = generic QA prompt (use for WebQSP lessons)")
    args = ap.parse_args()

    subset = Path(args.subset)
    rows = [json.loads(l) for l in open(subset, encoding="utf-8") if l.strip()]
    originals = [r for r in rows if "#les" not in r["qid"]]
    lessons = [r for r in rows if "#les" in r["qid"]]
    if not lessons:
        print(f"[probe] no lesson rows in {subset} (build with augment --mode lessons)", file=sys.stderr)
        return
    print(f"[probe] {len(lessons)} lessons | zero-shot {args.model}", file=sys.stderr)

    model, tok = load_model_tokenizer(args.model, load_4bit=args.load_4bit)
    user_tmpl = KQAPRO_CAUSAL_USER if args.prompt == "kqapro" else CAUSAL_USER
    _, detail = evaluate_records(model, tok, lessons, batch_size=args.batch_size,
                                 causal_user=user_tmpl)
    hit = {d["qid"]: d["hit1"] for d in detail}

    failed = [r for r in lessons if hit.get(r["qid"], 0.0) == 0.0]
    err = len(failed) / len(lessons)
    by_rel = Counter(r["rel"] for r in lessons)
    by_rel_fail = Counter(r["rel"] for r in failed)

    print("\n=== DPD headroom report (zero-shot lesson knowledge) ===")
    print(f"lessons: {len(lessons)} | FAILED (unknown to model): {len(failed)}  "
          f"=> headroom = {err:.1%}")
    print(f"{'relation':>18} {'fail/total':>12} {'err%':>7}")
    for rel, n in by_rel.most_common():
        f = by_rel_fail.get(rel, 0)
        print(f"{rel:>18} {f:>6}/{n:<5} {f/n:>6.1%}")
    print("\nreading: headroom above ~20% leaves room for lesson arms on MetaQA; "
          "below ~10% the model already knows most of these facts.")

    probe_out = subset.with_name(subset.stem + "_probe.json")
    probe_out.write_text(json.dumps(hit), encoding="utf-8")
    hard_out = subset.with_name(subset.stem + "_hard.jsonl")
    with open(hard_out, "w", encoding="utf-8") as f:
        for r in originals + failed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[probe] wrote {hard_out} ({len(originals)} originals + {len(failed)} failed lessons)",
          file=sys.stderr)
    print(f"[probe] wrote {probe_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
