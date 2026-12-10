"""KQA Pro comparison — reuse compare.py, pointed at the KQA runs dir.

Produces results/kqapro_runs/comparison.{md,png} + comparison_f1.{md,png}.
Compare to the matched-recipe `random` row; structural policies that beat it
indicate a real structural-selection effect on the rich KG (else: structure ~ random).
"""
from __future__ import annotations

import config
import compare

config.RUNS_DIR = config.KQAPRO_RUNS_DIR     # redirect compare's IO to the KQA runs

if __name__ == "__main__":
    compare.process_metric("hit1", "Hits@1")
    compare.process_metric("f1", "Entity-F1")
