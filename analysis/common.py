"""Shared helpers for re-deriving the reported numbers from saved result files.

Read-only on every result directory. No model is loaded, nothing is retrained or re-evaluated.

Statistical procedure (same as the paper, src/stats.py): per-question scores are averaged over the
available training seeds within each arm, questions are paired by qid, and the mean paired
difference is bootstrapped over questions (10,000 resamples, percentile interval).

The repository root is located by walking up from this file until a directory that contains
`src/config.py` is found; set TEACHER_CRUTCH_TOOL_ROOT to override (honoured by the scripts in analysis/ only: run_all.sh and the seed tools in src/ use their own checkout).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def find_root() -> Path:
    env = os.environ.get("TEACHER_CRUTCH_TOOL_ROOT")
    if env:
        return Path(env).resolve()
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "config.py").exists():
            return p
    raise SystemExit("cannot locate the repository root (no src/config.py above this file); set TEACHER_CRUTCH_TOOL_ROOT")


ROOT = find_root()
RS = ROOT / "results"
RUNS = RS / "runs"                      # closed-book SFT runs (MetaQA)
MQ = RS / "executor_runs"               # MetaQA path-verifier evaluations
WQ = RS / "webqsp_executor_runs"        # WebQSP verifier evaluations
EVD = RS / "qa_evidence_evals"          # generation with retrieved evidence
OUT = Path(__file__).resolve().parent / "out"
N_BOOT = 10000
BOOT_SEED = 0


def rel(p: Path) -> str:
    """Path relative to the repo root (for reports; never print machine paths)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def detail(run_dir: Path) -> list[dict]:
    return read_json(Path(run_dir) / "eval_detail.json")


def per_q(dirs, metric: str = "hit1", transform=None) -> dict[str, float]:
    """qid -> mean over the given run dirs (= training seeds) of `metric` (or transform(record))."""
    acc: dict[str, list[float]] = {}
    for d in dirs:
        for r in detail(d):
            v = float(transform(r)) if transform is not None else float(r[metric])
            acc.setdefault(r["qid"], []).append(v)
    n = len(list(dirs)) if not isinstance(dirs, list) else len(dirs)
    bad = [q for q, v in acc.items() if len(v) != n]
    if bad:
        raise SystemExit(f"{len(bad)} qids are not present in all {n} run dirs, e.g. {bad[:3]}")
    return {q: float(np.mean(v)) for q, v in acc.items()}


def hops(run_dir: Path) -> dict[str, str]:
    return {r["qid"]: str(r["hop"]) for r in detail(run_dir)}


def mean_of(d: dict[str, float], qids=None) -> float:
    qs = sorted(d) if qids is None else list(qids)
    return float(np.mean([d[q] for q in qs]))


def boot(diff: np.ndarray, levels=((2.5, 97.5),), n_boot: int = N_BOOT, seed: int = BOOT_SEED, chunk: int = 2000):
    """Percentile bootstrap of the mean of `diff` over questions. A fresh generator per call, so a
    contrast's interval does not depend on which other contrasts were computed before it."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, dtype=float)
    means = []
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        means.append(diff[rng.integers(0, len(diff), size=(k, len(diff)))].mean(axis=1))
    bs = np.concatenate(means)
    return [(float(np.percentile(bs, lo)), float(np.percentile(bs, hi))) for lo, hi in levels]


def contrast(a: dict[str, float], b: dict[str, float], qids=None, levels=((2.5, 97.5),), n_boot: int = N_BOOT,
             seed: int = BOOT_SEED) -> dict:
    """Paired contrast a - b over shared qids: mean, CI(s), n, and the two arm means."""
    qs = sorted(set(a) & set(b)) if qids is None else [q for q in qids if q in a and q in b]
    d = np.array([a[q] - b[q] for q in qs])
    cis = boot(d, levels=levels, n_boot=n_boot, seed=seed)
    out = {"mean": float(d.mean()), "ci95": list(cis[0]), "n": len(qs),
           "a_mean": float(np.mean([a[q] for q in qs])), "b_mean": float(np.mean([b[q] for q in qs])),
           "excludes_zero": bool(cis[0][0] > 0 or cis[0][1] < 0)}
    if len(levels) > 1:
        out["ci_extra"] = [list(c) for c in cis[1:]]
    return out


def fmt(c: dict, nd: int = 4) -> str:
    lo, hi = c["ci95"]
    return f"{c['mean']:+.{nd}f} [{lo:+.{nd}f},{hi:+.{nd}f}]{'*' if c['excludes_zero'] else ' '}"


def dump(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1))
    return p
