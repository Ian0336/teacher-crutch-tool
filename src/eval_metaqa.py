"""Stage 5 (eval) — MetaQA accuracy for a small model (seq2seq OR causal).

Task framing: generate a short answer entity for each question; correct if the
normalized prediction matches any gold answer (Hits@1, the standard MetaQA-style
metric for a generative model). Also reports token-F1.

Supports both architectures, detected from config.is_encoder_decoder:
  * seq2seq (Flan-T5): plain "Question..\nAnswer:" prompt, encode→generate→decode.
  * causal  (Qwen3):   chat template (thinking disabled), left-padded batch
                       generation, decode only the newly generated tokens.

Used as a CLI and as a library (sft_train.py runs a quick eval; analyze.py uses
the zero-shot proxy).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict

import config
from load_metaqa import load_qa

# seq2seq plain prompt / causal chat user message (MetaQA — movie domain)
SEQ2SEQ_TEMPLATE = "Answer the movie question.\nQuestion: {q}\nAnswer:"
CAUSAL_USER = "Answer the movie question with only the answer name(s), comma-separated.\nQuestion: {q}"
# KQA Pro (general Wikidata QA: answer is a name, number, or yes/no)
KQAPRO_SEQ2SEQ_TEMPLATE = "Answer the question.\nQuestion: {q}\nAnswer:"
KQAPRO_CAUSAL_USER = "Answer the question with only the answer (a name, a number, or yes/no) — nothing else.\nQuestion: {q}"
RAW_SEQ2SEQ_TEMPLATE = "{q}"
RAW_CAUSAL_USER = "{q}"
_SPLIT_RE = re.compile(r"\s*(?:\||,|;|\n|\band\b)\s*")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


# ---------------------------------------------------------------------------
# normalization + scoring
# ---------------------------------------------------------------------------
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def split_pred(text: str) -> list[str]:
    parts = [p for p in _SPLIT_RE.split(text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def extract_answer_span(text: str) -> str:
    """For clarification/rationale outputs '<reasoning> => <answers>' keep only the
    part after the LAST '=>' for scoring. Identity for plain predictions."""
    return text.split("=>")[-1].strip() if "=>" in text else text


def score_one(pred: str, gold: list[str]) -> dict:
    gold_norm = {norm(g) for g in gold}
    preds = [norm(p) for p in split_pred(pred)]
    pred_first = preds[0] if preds else ""
    hit1 = 1.0 if (pred_first in gold_norm or norm(pred) in gold_norm) else 0.0
    pred_set = set(preds)
    tp = len(pred_set & gold_norm)
    prec = tp / len(pred_set) if pred_set else 0.0
    rec = tp / len(gold_norm) if gold_norm else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    any_hit = 1.0 if tp else 0.0      # any predicted entity hits any gold (list-padding inflates this)
    return {"hit1": hit1, "any_hit": any_hit, "prec": prec, "rec": rec, "f1": f1}


# ---------------------------------------------------------------------------
# model loading + generation
# ---------------------------------------------------------------------------
def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype():
    """bf16 on CUDA; fp32 on MPS/CPU."""
    import torch
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def _is_seq2seq_cfg(cfg) -> bool:
    return bool(getattr(cfg, "is_encoder_decoder", False))


def is_seq2seq_model(model) -> bool:
    for obj in (model, getattr(model, "base_model", None)):
        cfg = getattr(obj, "config", None)
        if cfg is not None and getattr(cfg, "is_encoder_decoder", None) is not None:
            return bool(cfg.is_encoder_decoder)
    return False


def load_model_tokenizer(model_name_or_path: str, base_for_adapter: str | None = None,
                         load_4bit: bool = False):
    """Load model + tokenizer for either architecture. If base_for_adapter is set,
    load that base then apply the LoRA adapter at model_name_or_path. load_4bit uses
    NF4 quantization (needs bitsandbytes) for evaluating big (30B+) models."""
    import torch
    from transformers import (AutoConfig, AutoModelForCausalLM,
                              AutoModelForSeq2SeqLM, AutoTokenizer)

    base = base_for_adapter or model_name_or_path
    cfg = AutoConfig.from_pretrained(base)
    seq2seq = _is_seq2seq_cfg(cfg)
    Loader = AutoModelForSeq2SeqLM if seq2seq else AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(base)
    quant = load_4bit and not seq2seq
    if quant:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 bnb_4bit_use_double_quant=True)
        model = Loader.from_pretrained(base, quantization_config=bnb, device_map={"": 0})
    else:
        model = Loader.from_pretrained(base, dtype=pick_dtype())
    if base_for_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, model_name_or_path)

    if not seq2seq:
        tok.padding_side = "left"            # left-pad for batched causal generation
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    if not quant:                            # 4-bit models are placed by device_map
        model.to(get_device())
    model.eval()
    return model, tok


def _causal_prompt(tok, q: str, user_tmpl: str = CAUSAL_USER) -> str:
    msgs = [{"role": "user", "content": user_tmpl.format(q=q)}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, questions: list[str], *, batch_size: int = 32,
             max_new_tokens: int = 24, causal_user: str = CAUSAL_USER,
             seq2seq_tmpl: str = SEQ2SEQ_TEMPLATE, max_in: int = 160) -> list[str]:
    """max_in: prompt token budget (right-truncated beyond it). The default 160 is what every
    closed-book run used; prompts carrying evidence must pass a larger budget (a truncated
    prompt loses the assistant marker and the model continues the user turn instead)."""
    import torch
    device = get_device()
    seq2seq = is_seq2seq_model(model)
    if seq2seq:
        prompts = [seq2seq_tmpl.format(q=q) for q in questions]
    else:
        prompts = [_causal_prompt(tok, q, causal_user) for q in questions]

    out: list[str] = []
    n_over = 0
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        n_over += sum(len(ids) > max_in
                      for ids in tok(batch, add_special_tokens=seq2seq).input_ids)
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_in, add_special_tokens=seq2seq).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 num_beams=1, pad_token_id=tok.pad_token_id)
        if seq2seq:
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        else:
            new = gen[:, enc["input_ids"].shape[1]:]            # only generated tokens
            out.extend(strip_thinking(t) for t in tok.batch_decode(new, skip_special_tokens=True))
    if n_over:
        print(f"[generate] WARNING: {n_over}/{len(prompts)} prompts exceed max_in={max_in} tokens "
              "and were right-truncated", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# evaluate a set of records
# ---------------------------------------------------------------------------
METRIC_KEYS = ("hit1", "any_hit", "prec", "rec", "f1")


def evaluate_records(model, tok, records: list[dict], *, batch_size: int = 32,
                     causal_user: str = CAUSAL_USER, seq2seq_tmpl: str = SEQ2SEQ_TEMPLATE,
                     max_new_tokens: int = 24, max_in: int = 160) -> tuple[dict, list]:
    preds = generate(model, tok, [r["question"] for r in records], batch_size=batch_size,
                     causal_user=causal_user, seq2seq_tmpl=seq2seq_tmpl,
                     max_new_tokens=max_new_tokens, max_in=max_in)
    per_hop = defaultdict(lambda: {**{k: 0.0 for k in METRIC_KEYS}, "n": 0})
    tot = {**{k: 0.0 for k in METRIC_KEYS}, "n": 0}
    detail = []
    for r, p in zip(records, preds):
        s = score_one(extract_answer_span(p), r["answers"])
        h = r["hop"]
        for k in METRIC_KEYS:
            per_hop[h][k] += s[k]; tot[k] += s[k]
        per_hop[h]["n"] += 1; tot["n"] += 1
        # full n_answers (not truncated) so the detail file can be re-bucketed by
        # answer-set size later WITHOUT re-running inference.
        detail.append({"qid": r["qid"], "hop": h, "n_answers": len(r["answers"]),
                       "pred": p, "gold": r["answers"][:8], **s})

    def _avg(d: dict) -> dict:
        return {**{k: d[k] / d["n"] for k in METRIC_KEYS}, "n": d["n"]}

    res = {"overall": _avg(tot), "by_hop": {h: _avg(per_hop[h]) for h in sorted(per_hop)}}
    return res, detail


def sample_eval_set(n_per_hop: int = 600, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_hop = defaultdict(list)
    for r in load_qa("test"):
        by_hop[r["hop"]].append(r)
    out = []
    for hop in config.HOPS:
        recs = by_hop[hop]
        rng.shuffle(recs)
        out.extend(recs[:n_per_hop])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="path to a trained LoRA adapter dir")
    ap.add_argument("--model", default=config.SMALL_MODEL,
                    help="base model (zero-shot if --run omitted; else adapter base)")
    ap.add_argument("--n-per-hop", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--load-4bit", action="store_true", help="NF4 quantized load (30B+)")
    ap.add_argument("--max-new-tokens", type=int, default=24,
                    help="generation budget (use ~192 for clarify/rationale adapters)")
    args = ap.parse_args()

    config.ensure_dirs()
    if args.run:
        model, tok = load_model_tokenizer(args.run, base_for_adapter=args.model,
                                          load_4bit=args.load_4bit)
        tag = args.tag or args.run.rstrip("/").split("/")[-1]
    else:
        model, tok = load_model_tokenizer(args.model, load_4bit=args.load_4bit)
        tag = args.tag or f"zeroshot_{args.model.split('/')[-1]}"

    records = sample_eval_set(args.n_per_hop, seed=args.seed)
    print(f"[eval] evaluating {tag} on {len(records)} test questions...", file=sys.stderr)
    res, detail = evaluate_records(model, tok, records, batch_size=args.batch_size,
                                   max_new_tokens=args.max_new_tokens)

    out = config.RUNS_DIR / f"eval_{tag}.json"
    out.write_text(json.dumps({"tag": tag, "metrics": res}, indent=2), encoding="utf-8")
    (config.RUNS_DIR / f"eval_{tag}_detail.json").write_text(json.dumps(detail), encoding="utf-8")
    print(f"\n=== {tag} ===")
    print(json.dumps(res, indent=2))
    print(f"[eval] wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
