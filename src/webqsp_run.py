"""Driver (WebQSP) — train + eval each (policy × target × seed).

EPOCHS ARE LOCKED AT 3 for every run (lesson from the MetaQA epoch audit:
one config for the whole table). Fresh subprocess per step frees GPU memory.

  python src/webqsp_run.py --model Qwen/Qwen3-8B \
      --policies random nans_low nans_high --targets first random expand \
      --seeds 0 1 --batch-size 16 --skip-done
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import config

EPOCHS = 3.0   # locked — do not vary across the WebQSP table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["random", "nans_low", "nans_high"])
    ap.add_argument("--targets", nargs="+", default=["first", "random", "expand"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--model", default=config.SMALL_MODEL)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lesson-weight", type=float, default=1.0,
                    help="weighted DPD variant: pass through to sft_train.py")
    ap.add_argument("--lesson-pre-epochs", type=float, default=0.0,
                    help="two-stage DPD variant: pass through to sft_train.py")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    if args.lesson_weight <= 0:
        raise SystemExit("--lesson-weight must be > 0")
    if args.lesson_pre_epochs < 0:
        raise SystemExit("--lesson-pre-epochs must be >= 0")
    if args.lesson_pre_epochs > 0 and args.lesson_weight != 1.0:
        raise SystemExit("--lesson-weight and --lesson-pre-epochs are separate DPD variants; run them separately")

    env = {**os.environ, "PYTHONPATH": str(config.SRC_DIR)}
    model_short = args.model.split("/")[-1]
    config.webqsp_ensure_dirs()
    runs = [(p, t, s) for p in args.policies for t in args.targets for s in args.seeds]
    lw_suffix = "" if args.lesson_weight == 1.0 else f"_lw{args.lesson_weight:g}"
    pre_suffix = "" if args.lesson_pre_epochs == 0.0 else f"_pre{args.lesson_pre_epochs:g}"
    variant = []
    if args.lesson_weight != 1.0:
        variant.append(f"lesson_weight={args.lesson_weight:g}")
    if args.lesson_pre_epochs > 0:
        variant.append(f"lesson_pre_epochs={args.lesson_pre_epochs:g}")
    print(f"[webqsp-run] {len(runs)} runs | model={args.model} | epochs={EPOCHS} (locked)"
          f"{' | ' + ', '.join(variant) if variant else ''}", file=sys.stderr)

    for i, (policy, target, seed) in enumerate(runs, 1):
        subset = config.WEBQSP_SELECTION_DIR / f"{policy}.jsonl"
        if not subset.exists():
            print(f"[webqsp-run] SKIP {policy} (no {subset})", file=sys.stderr)
            continue
        tsuf = "" if target == "first" else f"_t{target}"
        run_dir = config.WEBQSP_RUNS_DIR / f"{model_short}__{policy}{tsuf}{lw_suffix}{pre_suffix}_seed{seed}"
        if args.skip_done and (run_dir / "eval.json").exists():
            print(f"[webqsp-run] skip done: {run_dir.name}", file=sys.stderr)
            continue
        print(f"\n[webqsp-run] ({i}/{len(runs)}) {policy} target={target} seed={seed}",
              file=sys.stderr)
        train = [args.python, str(config.SRC_DIR / "sft_train.py"),
                 "--subset", str(subset), "--run-name", policy,
                 "--out-root", str(config.WEBQSP_RUNS_DIR),
                 "--model", args.model, "--prompt", "kqapro", "--target", target,
                 "--epochs", str(EPOCHS), "--batch-size", str(args.batch_size),
                 "--seed", str(seed)]
        if args.lesson_weight != 1.0:
            train += ["--lesson-weight", str(args.lesson_weight)]
        if args.lesson_pre_epochs > 0:
            train += ["--lesson-pre-epochs", str(args.lesson_pre_epochs)]
        subprocess.run(train, check=True, cwd=str(config.ROOT), env=env)
        ev = [args.python, str(config.SRC_DIR / "webqsp_eval.py"), "--run", str(run_dir),
              "--model", args.model]
        if target == "clarify":
            ev += ["--max-new-tokens", "192"]
        subprocess.run(ev, check=True, cwd=str(config.ROOT), env=env)


if __name__ == "__main__":
    main()
