"""Driver — KQA Pro structural re-test (Stage 3-5).

For each policy x seed: train (sft_train: --subset KQA subset, --prompt kqapro,
--target expand, output into KQAPRO_RUNS_DIR) then kqapro_eval (val, grouped by
step-bucket), then kqapro_compare. Fresh subprocess per step so GPU memory frees.

  python src/kqapro_run.py --model Qwen/Qwen3-8B --batch-size 16 --skip-done
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import config

DEFAULT_POLICIES = [
    "random",
    "composite_low", "composite_high",
    "clustering_low", "clustering_high", "core_low", "core_high",
    "degree_low", "degree_high", "subgraph_low", "subgraph_high",
    "lqs_low", "lqs_high", "fiedler_low", "fiedler_high",
    "invkf_low", "invkf_high", "sentropy_low", "sentropy_high",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--model", default=config.SMALL_MODEL)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--target", default="expand")
    ap.add_argument("--n-per-diff", type=int, default=400)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--entity-only", action="store_true",
                    help="answer-type-matched re-test: train on entity-only subsets + eval on "
                         "entity-answer val; tags runs '_eo' so they don't clobber the mixed runs")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    env = {**os.environ, "PYTHONPATH": str(config.SRC_DIR)}
    model_short = args.model.split("/")[-1]
    tsuf = "" if args.target == "first" else f"_t{args.target}"
    eo = "_eo" if args.entity_only else ""        # answer-type-matched tag
    config.KQAPRO_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    runs = [(p, s) for p in args.policies for s in args.seeds]
    print(f"[kqa-run] {len(runs)} runs | model={args.model} target={args.target}", file=sys.stderr)

    for i, (policy, seed) in enumerate(runs, 1):
        subset = config.KQAPRO_SELECTION_DIR / f"{policy}.jsonl"
        if not subset.exists():
            print(f"[kqa-run] SKIP {policy} (no {subset} — run kqapro_selection.py)", file=sys.stderr)
            continue
        run_dir = config.KQAPRO_RUNS_DIR / f"{model_short}__{policy}{eo}{tsuf}_seed{seed}"
        if args.skip_done and (run_dir / "eval.json").exists():
            print(f"[kqa-run] skip done: {run_dir.name}", file=sys.stderr)
            continue
        print(f"\n[kqa-run] ({i}/{len(runs)}) train+eval {policy}{eo} seed={seed}", file=sys.stderr)

        train = [args.python, str(config.SRC_DIR / "sft_train.py"), "--subset", str(subset),
                 "--run-name", f"{policy}{eo}", "--out-root", str(config.KQAPRO_RUNS_DIR),
                 "--model", args.model, "--prompt", "kqapro", "--target", args.target,
                 "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--seed", str(seed)]
        if args.grad_checkpoint:
            train += ["--grad-checkpoint"]
        if args.load_4bit:
            train += ["--load-4bit"]
        subprocess.run(train, check=True, cwd=str(config.ROOT), env=env)

        ev = [args.python, str(config.SRC_DIR / "kqapro_eval.py"), "--run", str(run_dir),
              "--model", args.model, "--n-per-diff", str(args.n_per_diff)]
        if args.entity_only:
            ev += ["--entity-only"]
        if args.load_4bit:
            ev += ["--load-4bit"]
        subprocess.run(ev, check=True, cwd=str(config.ROOT), env=env)

    print("\n[kqa-run] aggregating...", file=sys.stderr)
    subprocess.run([args.python, str(config.SRC_DIR / "kqapro_compare.py")],
                   check=True, cwd=str(config.ROOT), env=env)


if __name__ == "__main__":
    main()
