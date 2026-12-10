"""Build the KQA Pro spectral LQS table (Fiedler λ2 / 1·Kirchhoff⁻¹ / spectral
entropy) on the KQA graph, seeded on each pooled question's topic entity.
Reuses features.build_lqs_features.  ->  data/kqapro/lqs_features.parquet
"""
from __future__ import annotations

import sys

import config
import features as feat
from load_kqapro import load_graph


def main() -> None:
    g = load_graph()
    print(f"[kqa-lqs] graph={g.number_of_nodes()} nodes; k_hop={config.LQS_K_HOP} "
          f"max_nodes={config.LQS_MAX_NODES} weights={config.LQS_WEIGHTS}", file=sys.stderr)
    df = feat.build_lqs_features(
        g, k_hop=config.LQS_K_HOP, max_nodes=config.LQS_MAX_NODES,
        max_visits=config.LQS_MAX_VISITS, weights=config.LQS_WEIGHTS,
        pctl=config.LQS_PCTL, aligned_path=config.KQAPRO_ALIGN_PATH)
    df.to_parquet(config.KQAPRO_LQS_FEATURES_PATH)
    n_ok = int(df["lqs"].notna().sum())
    print(f"[kqa-lqs] wrote {config.KQAPRO_LQS_FEATURES_PATH} ({len(df)} rows, "
          f"{n_ok} non-degenerate)", file=sys.stderr)
    print(df[["sg_n", "lambda2", "inv_kf", "spectral_entropy", "lqs"]].describe().T.to_string())


if __name__ == "__main__":
    main()
