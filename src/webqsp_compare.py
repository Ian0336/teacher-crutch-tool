"""WebQSP comparison — reuse compare.py, pointed at the WebQSP runs dir.

Produces results/webqsp_runs/comparison*.{md,png}. Metrics are computed from
WebQSP eval.json files; bucket reports are intentionally skipped because
WebQSP's eval grouping already uses answer-cardinality buckets.
"""
from __future__ import annotations

import config
import compare

config.RUNS_DIR = config.WEBQSP_RUNS_DIR

if __name__ == "__main__":
    for key, name in [("hit1", "Hits@1"), ("f1", "Entity-F1"),
                      ("prec", "Precision"), ("rec", "Recall"),
                      ("any_hit", "Any-Hit")]:
        compare.process_metric(key, name)
