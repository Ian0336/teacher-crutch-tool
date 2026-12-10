"""Driver — run the full selection experiment: train+eval every policy x seed,
then aggregate. Each (policy, seed) runs in a fresh subprocess so MPS memory is
released between runs.

  python src/run_experiment.py                      # all policies, default seeds
  python src/run_experiment.py --policies random composite_high --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import config

DEFAULT_POLICIES = ["random", "hop_stratified", "composite_high",
                    "composite_low", "subgraph_high", "degree_high",
                    "composite_high_strat", "composite_low_strat"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--eval-per-hop", type=int, default=300)
    ap.add_argument("--model", default=None, help="override model (else config.SMALL_MODEL)")
    ap.add_argument("--batch-size", type=int, default=None, help="per-device train batch (bump on GPU)")
    ap.add_argument("--target", choices=["first", "all", "random", "expand", "clarify",
                                         "kgexpl", "boundary", "disc"], default="first",
                    help="SFT target mode (de-confound / target tuning / KG explanation / boundary / disc)")
    ap.add_argument("--prompt", choices=["metaqa", "kqapro", "raw"], default="metaqa",
                    help="pass-through prompt domain to sft_train.py")
    ap.add_argument("--expand-k", type=int, default=None, help="pass-through --expand-k")
    ap.add_argument("--lr", type=float, default=None, help="pass-through learning rate (sweep)")
    ap.add_argument("--max-in", type=int, default=None,
                    help="pass-through input token budget for longer auxiliary prompts")
    ap.add_argument("--max-out", type=int, default=None,
                    help="pass-through output token budget")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="pass-through budget — subsample each subset to N (budget sweep)")
    ap.add_argument("--lesson-weight", type=float, default=1.0,
                    help="pass-through weighted DPD variant to sft_train.py")
    ap.add_argument("--lesson-pre-epochs", type=float, default=0.0,
                    help="pass-through two-stage DPD variant to sft_train.py")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="pass --grad-checkpoint to sft_train (~14B bf16 on one GPU)")
    ap.add_argument("--load-4bit", action="store_true",
                    help="pass --load-4bit to sft_train (QLoRA, 30B+ on one GPU)")
    ap.add_argument("--lora-target", choices=["attn", "attn+mlp", "full"], default="attn",
                    help="pass-through to sft_train: attn (default) / attn+mlp (unfreeze FFN) / full")
    ap.add_argument("--optim", default=None,
                    choices=["adamw_torch", "adamw_8bit", "paged_adamw_8bit", "adafactor"],
                    help="pass-through optimizer (default: paged_adamw_8bit for --lora-target full)")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip (policy,seed) whose eval.json already exists — resumable long runs")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    if args.lesson_weight <= 0:
        raise SystemExit("--lesson-weight must be > 0")
    if args.lesson_pre_epochs < 0:
        raise SystemExit("--lesson-pre-epochs must be >= 0")
    if args.lesson_pre_epochs > 0 and args.lesson_weight != 1.0:
        raise SystemExit("--lesson-weight and --lesson-pre-epochs are separate DPD variants; run them separately")

    src = str(config.SRC_DIR)
    model_short = (args.model or config.SMALL_MODEL).split("/")[-1]
    tsuffix = "" if args.target == "first" else f"_t{args.target}"
    bsuffix = f"_n{args.max_examples}" if args.max_examples else ""
    lrsuffix = f"_lr{args.lr:g}" if args.lr is not None else ""
    esuffix = "" if abs(args.epochs - 3.0) < 1e-9 else f"_e{args.epochs:g}"
    lw_suffix = "" if args.lesson_weight == 1.0 else f"_lw{args.lesson_weight:g}"
    pre_suffix = "" if args.lesson_pre_epochs == 0.0 else f"_pre{args.lesson_pre_epochs:g}"
    lt_suffix = {"attn": "", "attn+mlp": "_ltmlp", "full": "_ltfull"}[args.lora_target]
    psuffix = "" if args.prompt == "metaqa" else f"_p{args.prompt}"
    runs = [(p, s) for p in args.policies for s in args.seeds]
    print(f"[run] {len(runs)} runs: policies={args.policies} seeds={args.seeds}",
          file=sys.stderr)

    for i, (policy, seed) in enumerate(runs, 1):
        subset = config.SELECTION_DIR / f"{policy}.jsonl"
        if not subset.exists():
            print(f"[run] SKIP {policy} (no subset {subset} — run selection.py)", file=sys.stderr)
            continue
        if args.skip_done:
            done = (config.RUNS_DIR
                    / f"{model_short}__{policy}{tsuffix}{bsuffix}{lrsuffix}{esuffix}{lw_suffix}{pre_suffix}{lt_suffix}{psuffix}_seed{seed}" / "eval.json")
            if done.exists():
                print(f"[run] skip done: {done.parent.name}", file=sys.stderr)
                continue
        print(f"\n[run] ({i}/{len(runs)}) train+eval policy={policy} seed={seed}",
              file=sys.stderr)
        cmd = [args.python, str(config.SRC_DIR / "sft_train.py"),
               "--policy", policy, "--seed", str(seed),
               "--epochs", str(args.epochs), "--eval",
               "--eval-per-hop", str(args.eval_per_hop)]
        if args.model:
            cmd += ["--model", args.model]
        if args.batch_size:
            cmd += ["--batch-size", str(args.batch_size)]
        if args.target != "first":
            cmd += ["--target", args.target]
        if args.prompt != "metaqa":
            cmd += ["--prompt", args.prompt]
        if args.expand_k is not None:
            cmd += ["--expand-k", str(args.expand_k)]
        if args.lr is not None:
            cmd += ["--lr", str(args.lr)]
        if args.max_in is not None:
            cmd += ["--max-in", str(args.max_in)]
        if args.max_out is not None:
            cmd += ["--max-out", str(args.max_out)]
        if args.max_examples:
            cmd += ["--max-examples", str(args.max_examples)]
        if args.lesson_weight != 1.0:
            cmd += ["--lesson-weight", str(args.lesson_weight)]
        if args.lesson_pre_epochs > 0:
            cmd += ["--lesson-pre-epochs", str(args.lesson_pre_epochs)]
        if args.grad_checkpoint:
            cmd += ["--grad-checkpoint"]
        if args.load_4bit:
            cmd += ["--load-4bit"]
        if args.lora_target != "attn":
            cmd += ["--lora-target", args.lora_target]
        if args.optim:
            cmd += ["--optim", args.optim]
        subprocess.run(cmd, check=True, cwd=str(config.ROOT),
                       env={**_os_environ(), "PYTHONPATH": src})

    print("\n[run] aggregating...", file=sys.stderr)
    subprocess.run([args.python, str(config.SRC_DIR / "compare.py")],
                   check=True, cwd=str(config.ROOT),
                   env={"PYTHONPATH": src, **_os_environ()})


def _os_environ() -> dict:
    import os
    return dict(os.environ)


if __name__ == "__main__":
    main()
