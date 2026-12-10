"""Stage 5 (train) — LoRA SFT of a small model on a selected subset.

Supports both architectures (detected from config.is_encoder_decoder):
  * seq2seq (Flan-T5): Seq2SeqTrainer, LoRA on q/v, input=question template,
    target=first gold answer.
  * causal  (Qwen3):   Trainer, LoRA on attention proj, chat-templated prompt
    (thinking disabled) with prompt tokens masked (-100) so loss is on the answer.

Run dirs are model-tagged (`<model>__<policy>_seed<seed>`) so multiple models
coexist under results/runs/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import config
from eval_metaqa import (CAUSAL_USER, SEQ2SEQ_TEMPLATE, KQAPRO_CAUSAL_USER,
                         KQAPRO_SEQ2SEQ_TEMPLATE, RAW_CAUSAL_USER,
                         RAW_SEQ2SEQ_TEMPLATE, pick_dtype)


def load_subset(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _causal_prompt(tok, q: str, user_tmpl: str = CAUSAL_USER) -> str:
    return _causal_prompt_content(tok, user_tmpl.format(q=q))


def _causal_prompt_content(tok, content: str) -> str:
    msgs = [{"role": "user", "content": content}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


KGEXPL_USER = (
    "Answer the movie question. First write the relevant KG facts that support "
    "the answer, then write '=>' and the final answer name(s).\nQuestion: {q}"
)

BOUNDARY_USER = (
    "Answer the movie question by identifying the complete answer-set boundary. "
    "State the correct answer set and similar incorrect entities, then write "
    "'=>' and the final answer name(s).\nQuestion: {q}"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--policy", help="selection policy (results/selection_runs/<p>.jsonl)")
    g.add_argument("--subset", help="explicit path to a subset jsonl")
    ap.add_argument("--model", default=config.SMALL_MODEL)
    ap.add_argument("--run-name", default=None,
                    help="override the policy part of the run tag (for --subset runs, e.g. KQA)")
    ap.add_argument("--out-root", default=None,
                    help="override the results/runs output dir (e.g. KQA's separate runs dir)")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 seq2seq; causal 1e-4 when the hidden size is >= 2048, else 2e-4")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-examples", type=int, default=None,
                    help="subsample the subset to N examples (budget sweep, no re-selection)")
    ap.add_argument("--max-in", type=int, default=96)
    ap.add_argument("--max-out", type=int, default=24)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--eval-per-hop", type=int, default=300)
    ap.add_argument("--target", choices=["first", "all", "random", "expand", "clarify",
                                         "kgexpl", "boundary", "disc"], default="first",
                    help="SFT target: first / all (joined) / one random gold answer / "
                         "expand (one training row per gold answer, cap --expand-k) / "
                         "clarify (subset's `clarify` reasoning + ' => ' + joined answers; "
                         "build subsets with augment.py --mode clarify) / "
                         "kgexpl (answer rows + KG explanation rows; build with "
                         "augment.py --mode kgexpl) / boundary (answer rows + hard-negative "
                         "boundary rows; build with augment.py --mode boundary) / "
                         "disc (expand baseline + decoupled #disc selection rows; build with "
                         "augment.py --mode disc)")
    ap.add_argument("--expand-k", type=int, default=4,
                    help="for --target expand: max gold answers to expand per question")
    ap.add_argument("--prompt", choices=["metaqa", "kqapro", "raw"], default="metaqa",
                    help="prompt domain (raw = use the row question as the full instruction)")
    ap.add_argument("--lesson-weight", type=float, default=1.0,
                    help="multiply DPD lesson-row loss by this weight; lesson rows are qid containing #les")
    ap.add_argument("--lesson-pre-epochs", type=float, default=0.0,
                    help="two-stage DPD: train this many epochs on lesson rows, then --epochs on originals")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="gradient checkpointing — only needed for ~14B bf16 on one GPU")
    ap.add_argument("--load-4bit", action="store_true",
                    help="QLoRA: 4-bit NF4 base (needs bitsandbytes) — for 30B+ on one GPU")
    ap.add_argument("--lora-target", choices=["attn", "attn+mlp", "full"], default="attn",
                    help="what to train: attn = LoRA on attention q/k/v/o (default, original) / "
                         "attn+mlp = LoRA on attention + MLP/FFN (gate/up/down) — unfreezes the "
                         "FFN layers where factual knowledge is localized / full = full-parameter "
                         "fine-tuning, no LoRA (needs lots of VRAM — not for 8B on one 32GB GPU)")
    ap.add_argument("--optim", default=None,
                    choices=["adamw_torch", "adamw_8bit", "paged_adamw_8bit", "adafactor"],
                    help="HF optimizer. Default: adamw_torch for LoRA, paged_adamw_8bit for "
                         "--lora-target full (full-FT AdamW fp32 states OOM a single 32GB GPU)")
    args = ap.parse_args()
    if args.lesson_weight <= 0:
        raise SystemExit("--lesson-weight must be > 0")
    if args.lesson_pre_epochs < 0:
        raise SystemExit("--lesson-pre-epochs must be >= 0")
    if args.lesson_pre_epochs > 0 and args.lesson_weight != 1.0:
        raise SystemExit("--lesson-weight and --lesson-pre-epochs are separate DPD variants; run them separately")
    if args.lora_target == "full" and args.load_4bit:
        raise SystemExit("--lora-target full is incompatible with --load-4bit (cannot full-FT a 4-bit base)")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM,
                              AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                              TrainingArguments, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              set_seed)

    set_seed(args.seed)
    config.ensure_dirs()

    subset_path = args.subset or (config.SELECTION_DIR / f"{args.policy}.jsonl")
    policy_name = args.run_name or args.policy or "custom"
    model_short = args.model.split("/")[-1]
    # encode non-default tuning knobs in the tag so sweeps don't collide
    tsuffix = "" if args.target == "first" else f"_t{args.target}"
    bsuffix = f"_n{args.max_examples}" if args.max_examples else ""
    lrsuffix = f"_lr{args.lr:g}" if args.lr is not None else ""
    esuffix = "" if abs(args.epochs - 3.0) < 1e-9 else f"_e{args.epochs:g}"
    lw_suffix = "" if args.lesson_weight == 1.0 else f"_lw{args.lesson_weight:g}"
    pre_suffix = "" if args.lesson_pre_epochs == 0.0 else f"_pre{args.lesson_pre_epochs:g}"
    lt_suffix = {"attn": "", "attn+mlp": "_ltmlp", "full": "_ltfull"}[args.lora_target]
    # Only the raw-prompt path-verifier needs a distinct name (_praw); kqapro (WebQSP / KQA Pro)
    # and metaqa stay unsuffixed so run-dir names match the existing seed0/1 + webqsp_run.py.
    psuffix = f"_p{args.prompt}" if args.prompt == "raw" else ""
    tag = f"{model_short}__{policy_name}{tsuffix}{bsuffix}{lrsuffix}{esuffix}{lw_suffix}{pre_suffix}{lt_suffix}{psuffix}_seed{args.seed}"
    out_dir = (Path(args.out_root) if args.out_root else config.RUNS_DIR) / tag
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    recs = load_subset(subset_path)
    if args.max_examples and len(recs) > args.max_examples:   # budget sweep
        import random as _r
        _r.Random(args.seed).shuffle(recs)
        recs = recs[:args.max_examples]

    _cfg = AutoConfig.from_pretrained(args.model)
    seq2seq = bool(getattr(_cfg, "is_encoder_decoder", False))
    if args.lr is not None:                          # explicit override
        lr = args.lr
    elif seq2seq:
        lr = config.SEQ2SEQ_LR
    else:                                            # causal: scale-dependent default
        _hidden = getattr(_cfg, "hidden_size", 0) or 0
        lr = config.CAUSAL_LR_LARGE if _hidden >= config.CAUSAL_LARGE_HIDDEN else config.CAUSAL_LR_SMALL
    print(f"[train] {tag}: {len(recs)} ex | arch={'seq2seq' if seq2seq else 'causal'} | "
          f"lr={lr}{'' if args.lr is not None else ' (auto by size)'}", file=sys.stderr)

    tok = AutoTokenizer.from_pretrained(args.model)

    import random as _random
    _trng = _random.Random(args.seed)

    def _target(ans: list[str]) -> str:
        if not ans:
            return ""
        if args.target == "all":
            return " | ".join(ans[:8])      # multi-answer supervision (de-confound)
        if args.target == "random":
            return _trng.choice(ans)        # random gold answer (de-confound)
        return ans[0]                        # default: first gold answer

    def _is_lesson(r: dict) -> bool:
        return "#les" in str(r.get("qid", ""))

    def _pair(r: dict, target: str, user_content: str = "") -> dict:
        is_lesson = _is_lesson(r)
        # A subset row may carry its own full prompt (`user_content`, e.g. the KG-evidence rows
        # of metaqa_qa_evidence.py, 2026-10-26); explicit callers still take precedence.
        return {"qid": r.get("qid"), "question": r["question"], "target": target,
                "user_content": user_content or str(r.get("user_content") or ""),
                "is_lesson": is_lesson,
                "loss_weight": args.lesson_weight if is_lesson else 1.0}

    def _answer_set(r: dict) -> str:
        return " | ".join(r["answers"][:8])

    def _expand_pairs(r: dict) -> list[dict]:
        return [_pair(r, a) for a in (r["answers"][:args.expand_k] or [""])]

    if args.target == "expand":              # one row per gold answer (cap expand_k)
        pairs = [_pair(r, a)
                 for r in recs for a in (r["answers"][:args.expand_k] or [""])]
    elif args.target == "clarify":           # clarification reasoning => full answer set
        def _ctgt(r: dict) -> str:
            ans = " | ".join(r["answers"][:8])
            c = (r.get("clarify") or "").strip()
            return f"{c} => {ans}" if c else ans   # no-tree rows fall back to target=all format
        pairs = [_pair(r, _ctgt(r)) for r in recs]
    elif args.target == "kgexpl":
        pairs = []
        for r in recs:
            pairs.extend(_expand_pairs(r))
            expl = (r.get("kg_explain") or "").strip()
            if expl:
                pairs.append(_pair(
                    r, f"{expl} => {_answer_set(r)}",
                    user_content=KGEXPL_USER.format(q=r["question"]),
                ))
    elif args.target == "boundary":
        pairs = []
        for r in recs:
            pairs.extend(_expand_pairs(r))
            boundary = (r.get("boundary") or "").strip()
            if boundary:
                pairs.append(_pair(
                    r, f"{boundary} => {_answer_set(r)}",
                    user_content=BOUNDARY_USER.format(q=r["question"]),
                ))
    elif args.target == "disc":              # disc: decoupled discrimination rows
        pairs = []                            # original QA = exact expand baseline; #disc rows
        for r in recs:                        # carry the selection question + gold-among-options
            if "#disc" in str(r.get("qid", "")):
                pairs.append(_pair(r, _answer_set(r)))
            else:
                pairs.extend(_expand_pairs(r))
    else:
        pairs = [_pair(r, _target(r["answers"])) for r in recs]
    lesson_pairs = [p for p in pairs if p["is_lesson"]]
    original_pairs = [p for p in pairs if not p["is_lesson"]]
    two_stage = args.lesson_pre_epochs > 0.0
    if args.lesson_weight != 1.0 and not lesson_pairs:
        raise SystemExit("--lesson-weight was set, but the subset has no #les lesson rows")
    if two_stage:
        if not lesson_pairs:
            raise SystemExit("--lesson-pre-epochs was set, but the subset has no #les lesson rows")
        if not original_pairs:
            raise SystemExit("--lesson-pre-epochs was set, but the subset has no original rows")
    use_weighted_loss = args.lesson_weight != 1.0 and not two_stage
    max_out = args.max_out
    if args.target in ("all", "disc"):
        max_out = max(max_out, 64)           # multi-entity selection target
    elif args.target in ("clarify", "kgexpl", "boundary"):
        max_out = max(max_out, 192)          # reasoning clauses + enumeration are long
    if args.prompt == "kqapro":
        user_tmpl, seq2seq_tmpl = KQAPRO_CAUSAL_USER, KQAPRO_SEQ2SEQ_TEMPLATE
    elif args.prompt == "raw":
        user_tmpl, seq2seq_tmpl = RAW_CAUSAL_USER, RAW_SEQ2SEQ_TEMPLATE
    else:
        user_tmpl, seq2seq_tmpl = CAUSAL_USER, SEQ2SEQ_TEMPLATE
    print(f"[train] target={args.target} prompt={args.prompt} -> {len(pairs)} training rows "
          f"({len(original_pairs)} original, {len(lesson_pairs)} lesson; "
          f"{sum(1 for p in pairs if p['user_content'])} with a row-level user_content prompt)",
          file=sys.stderr)
    if use_weighted_loss:
        print(f"[train] lesson loss weight={args.lesson_weight:g}", file=sys.stderr)
    if two_stage:
        print(f"[train] two-stage DPD: {args.lesson_pre_epochs:g} lesson epochs, "
              f"then {args.epochs:g} original epochs", file=sys.stderr)

    if seq2seq:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=pick_dtype())
        if args.lora_target == "full":
            pass                              # full-parameter fine-tuning: no PEFT wrap
        else:
            if args.lora_target == "attn+mlp":
                print("[train] note: --lora-target attn+mlp not wired for seq2seq; "
                      "using attn (q/v) LoRA", file=sys.stderr)
            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q", "v"]))

        def tok_fn(b):
            prompts = [u if u else seq2seq_tmpl.format(q=q)
                       for q, u in zip(b["question"], b["user_content"])]
            mi = tok(prompts,
                     max_length=args.max_in, truncation=True)
            mi["labels"] = tok(text_target=b["target"], max_length=max_out,
                               truncation=True)["input_ids"]
            if use_weighted_loss:
                mi["loss_weight"] = [float(w) for w in b["loss_weight"]]
            return mi

        def build_ds(rows: list[dict]) -> Dataset:
            ds = Dataset.from_list(rows)
            return ds.map(tok_fn, batched=True, remove_columns=ds.column_names)
    else:
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"           # right-pad for training
        if args.load_4bit:                   # QLoRA — 4-bit base for 30B+ on one GPU
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.bfloat16,
                                     bnb_4bit_use_double_quant=True)
            model = AutoModelForCausalLM.from_pretrained(
                args.model, quantization_config=bnb, device_map={"": 0})
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=args.grad_checkpoint)
        else:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=pick_dtype())
        if args.lora_target == "full":
            pass                              # full-parameter fine-tuning: no PEFT wrap
        else:
            _attn = ["q_proj", "k_proj", "v_proj", "o_proj"]
            _mlp = ["gate_proj", "up_proj", "down_proj"]
            _mods = _attn + _mlp if args.lora_target == "attn+mlp" else _attn
            model = get_peft_model(model, LoraConfig(
                task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=_mods))

        def tok_fn(ex):
            prompt = (_causal_prompt_content(tok, ex["user_content"])
                      if ex.get("user_content") else
                      _causal_prompt(tok, ex["question"], user_tmpl))
            p_ids = tok(prompt, add_special_tokens=False, truncation=True,
                        max_length=args.max_in).input_ids
            a_ids = tok(ex["target"] + tok.eos_token, add_special_tokens=False,
                        truncation=True, max_length=max_out).input_ids
            out = {"input_ids": p_ids + a_ids, "attention_mask": [1] * (len(p_ids) + len(a_ids)),
                   "labels": [-100] * len(p_ids) + a_ids}
            if use_weighted_loss:
                out["loss_weight"] = float(ex["loss_weight"])
            return out

        def build_ds(rows: list[dict]) -> Dataset:
            ds = Dataset.from_list(rows)
            return ds.map(tok_fn, remove_columns=ds.column_names)

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    else:                                    # full-FT: plain HF model, no PEFT helper
        _ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _nall = sum(p.numel() for p in model.parameters())
        print(f"[train] full-FT: {_ntr:,}/{_nall:,} params trainable (100%)", file=sys.stderr)
    # bf16 path enables checkpointing via TrainingArguments; the 4-bit path already
    # enabled it inside prepare_model_for_kbit_training, so don't double-apply.
    gc_in_args = args.grad_checkpoint and not args.load_4bit
    if gc_in_args:
        model.config.use_cache = False
        model.enable_input_require_grads()   # so checkpointing works through LoRA
    optim_choice = args.optim or (           # full-FT AdamW fp32 states OOM 32GB; page them
        "paged_adamw_8bit" if args.lora_target == "full" else "adamw_torch")
    print(f"[train] optim={optim_choice}", file=sys.stderr)
    base_collator = DataCollatorForSeq2Seq(tok, model=model)
    if use_weighted_loss:
        def collator(features):
            cleaned, weights = [], []
            for f in features:
                f = dict(f)
                weights.append(float(f.pop("loss_weight", 1.0)))
                cleaned.append(f)
            batch = base_collator(cleaned)
            batch["loss_weight"] = torch.tensor(weights, dtype=torch.float32)
            return batch
    else:
        collator = base_collator

    use_cuda = torch.cuda.is_available()
    if seq2seq:
        TrainingArgsCls = Seq2SeqTrainingArguments
        TrainerCls = Seq2SeqTrainer
    else:
        TrainingArgsCls = TrainingArguments
        TrainerCls = Trainer

    if use_weighted_loss:
        BaseTrainerCls = TrainerCls

        class LessonWeightedTrainer(BaseTrainerCls):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                weights = inputs.pop("loss_weight", None)
                if weights is None:
                    return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
                labels = inputs.get("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                if seq2seq:
                    loss_logits, loss_labels = logits, labels
                else:
                    loss_logits = logits[..., :-1, :].contiguous()
                    loss_labels = labels[..., 1:].contiguous()
                vocab = loss_logits.size(-1)
                token_loss = torch.nn.functional.cross_entropy(
                    loss_logits.reshape(-1, vocab),
                    loss_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape(loss_labels.shape)
                mask = loss_labels.ne(-100)
                weights = weights.to(token_loss.device).view(-1, 1)
                denom = (mask.float() * weights).sum().clamp_min(1.0)
                loss = (token_loss * mask.float() * weights).sum() / denom
                return (loss, outputs) if return_outputs else loss

        TrainerCls = LessonWeightedTrainer

    def make_trainer(train_ds: Dataset, epochs: float):
        common = dict(output_dir=str(out_dir), num_train_epochs=epochs,
                      per_device_train_batch_size=args.batch_size, learning_rate=lr,
                      logging_steps=25, save_strategy="no", report_to=[], optim=optim_choice,
                      dataloader_pin_memory=use_cuda, bf16=use_cuda, seed=args.seed,
                      gradient_checkpointing=gc_in_args,
                      gradient_checkpointing_kwargs={"use_reentrant": False})
        targs = TrainingArgsCls(**common)
        try:
            return TrainerCls(model=model, args=targs, train_dataset=train_ds,
                              data_collator=collator, processing_class=tok)
        except TypeError:
            return TrainerCls(model=model, args=targs, train_dataset=train_ds,
                              data_collator=collator, tokenizer=tok)

    t0 = time.time()
    if two_stage:
        make_trainer(build_ds(lesson_pairs), args.lesson_pre_epochs).train()
        make_trainer(build_ds(original_pairs), args.epochs).train()
    else:
        make_trainer(build_ds(pairs), args.epochs).train()
    dt = time.time() - t0
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "train_meta.json").write_text(json.dumps(
        {"tag": tag, "policy": policy_name, "target": args.target, "model": args.model,
         "arch": "seq2seq" if seq2seq else "causal", "n_examples": len(recs),
         "n_rows": len(pairs), "n_original_rows": len(original_pairs),
         "n_lesson_rows": len(lesson_pairs), "max_examples": args.max_examples,
         "epochs": args.epochs, "prompt": args.prompt, "lesson_weight": args.lesson_weight,
         "lesson_pre_epochs": args.lesson_pre_epochs, "two_stage": two_stage,
         "batch_size": args.batch_size,
         "max_in": args.max_in, "max_out": max_out,
         "grad_checkpoint": args.grad_checkpoint, "lora_target": args.lora_target,
         "optim": optim_choice,
         "lr": lr, "lr_explicit": args.lr is not None,
         "seed": args.seed, "train_seconds": round(dt, 1)},
        indent=2), encoding="utf-8")
    _what = "full model" if args.lora_target == "full" else "adapter"
    print(f"[train] saved {_what} to {out_dir} ({dt:.1f}s)", file=sys.stderr)

    if args.eval:
        from eval_metaqa import evaluate_records, sample_eval_set
        tok.padding_side = "left"            # left-pad for generation
        model.eval()
        mnt = 192 if args.target in ("clarify", "kgexpl", "boundary") else 24
        res, detail = evaluate_records(model, tok, sample_eval_set(args.eval_per_hop, seed=0),
                                       batch_size=32, max_new_tokens=mnt)
        (out_dir / "eval.json").write_text(
            json.dumps({"tag": tag, "metrics": res}, indent=2), encoding="utf-8")
        (out_dir / "eval_detail.json").write_text(json.dumps(detail), encoding="utf-8")
        print(f"\n=== quick eval: {tag} ===")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
