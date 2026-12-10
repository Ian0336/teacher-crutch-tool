"""Central paths + constants of the pipeline.

Lives inside src/ so that sibling modules can `import config` directly when run
as scripts (the script's own directory is on sys.path).
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent          # <repo>/src
ROOT = SRC_DIR.parent                              # <repo>

DATA_DIR = ROOT / "data" / "metaqa"
RAW_DIR = DATA_DIR / "raw"                          # downloaded MetaQA files (as-is)
QA_DIR = DATA_DIR / "qa"                            # normalized qa_{split}.jsonl

GRAPH_PATH = DATA_DIR / "kg_graph.pkl"             # networkx.MultiDiGraph
NAME_INDEX_PATH = DATA_DIR / "name_index.pkl"      # lowercased name -> [node]
NODE_METRICS_PATH = DATA_DIR / "node_metrics.parquet"  # precomputed per-node topology
KG_STATS_PATH = DATA_DIR / "kg_stats.json"

RESULTS_DIR = ROOT / "results"
FEATURES_PATH = RESULTS_DIR / "features.parquet"   # per-example KG signals
LQS_FEATURES_PATH = RESULTS_DIR / "lqs_features.parquet"  # per-example spectral LQS
ALIGN_DIR = RESULTS_DIR / "aligned"                # aligned_{split}.jsonl
ANALYSIS_DIR = RESULTS_DIR / "analysis"
SELECTION_DIR = RESULTS_DIR / "selection_runs"
RUNS_DIR = RESULTS_DIR / "runs"                    # SFT checkpoints + eval logs
EXECUTOR_DIR = RESULTS_DIR / "executor_runs"       # path-executor / verifier evals

# ---------------------------------------------------------------------------
# KQA Pro dataset (Wikidata-subset KB; richer/denser KG than MetaQA — used to
# re-test the structural signals where the graph actually has rich structure).
# HF mirror drt/kqa_pro: kb.json (concepts+entities), train.json, val.json.
# Note: single-answer + multiple-choice, so n_answers≈1 (ambiguity signal N/A);
# this is the *structural*-signal re-test. Held-out eval = val (test is hidden).
# ---------------------------------------------------------------------------
KQAPRO_HF_REPO = "drt/kqa_pro"
KQAPRO_DATA_DIR = ROOT / "data" / "kqapro"
KQAPRO_RAW_DIR = KQAPRO_DATA_DIR / "raw"
KQAPRO_QA_DIR = KQAPRO_DATA_DIR / "qa"
KQAPRO_GRAPH_PATH = KQAPRO_DATA_DIR / "kg_graph.pkl"
KQAPRO_NAME_INDEX_PATH = KQAPRO_DATA_DIR / "name_index.pkl"
KQAPRO_NODE_METRICS_PATH = KQAPRO_DATA_DIR / "node_metrics.parquet"
KQAPRO_STATS_PATH = KQAPRO_DATA_DIR / "kg_stats.json"
KQAPRO_ALIGN_PATH = KQAPRO_DATA_DIR / "aligned_train.jsonl"
KQAPRO_FEATURES_PATH = ROOT / "results" / "kqapro_features.parquet"
KQAPRO_LQS_FEATURES_PATH = KQAPRO_DATA_DIR / "lqs_features.parquet"
KQAPRO_SPLITS = ("train", "val")
# difficulty buckets from KoPL program length (KQA Pro has no hop label)
KQAPRO_STEP_BUCKETS = [(0, 3, "simple"), (4, 5, "medium"), (6, 999, "complex")]
KQAPRO_DIFFS = ("simple", "medium", "complex")
KQAPRO_SELECTION_DIR = KQAPRO_DATA_DIR / "selection_runs"
KQAPRO_RUNS_DIR = ROOT / "results" / "kqapro_runs"      # SFT runs (kept separate from MetaQA)
KQAPRO_SELECTION_BUDGET = 1500


def kqapro_ensure_dirs() -> None:
    for d in (KQAPRO_DATA_DIR, KQAPRO_RAW_DIR, KQAPRO_QA_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# WebQSP (NSM/GraftNet-preprocessed; data/webqsp/{train,dev,test}_simple.json).
# The 2nd MULTI-ANSWER dataset: core replication of the cardinality confound +
# target sweep + (later) lessons. Entities are Freebase MIDs; answers carry
# surface text, so the core replication never touches the KG. Eval groups by
# answer-set-cardinality bucket (no hop label).
# ---------------------------------------------------------------------------
WEBQSP_DATA_DIR = ROOT / "data" / "webqsp"
WEBQSP_QA_DIR = WEBQSP_DATA_DIR / "qa"
WEBQSP_SELECTION_DIR = WEBQSP_DATA_DIR / "selection_runs"
WEBQSP_RUNS_DIR = ROOT / "results" / "webqsp_runs"
WEBQSP_EXECUTOR_DIR = ROOT / "results" / "webqsp_executor_runs"
WEBQSP_SPLITS = ("train", "dev", "test")
WEBQSP_SELECTION_BUDGET = 1500
WEBQSP_NCARD_BUCKETS = [(1, 1, "1"), (2, 3, "2-3"), (4, 8, "4-8"), (9, 10**9, "9+")]


def webqsp_ensure_dirs() -> None:
    for d in (WEBQSP_QA_DIR, WEBQSP_SELECTION_DIR, WEBQSP_RUNS_DIR, WEBQSP_EXECUTOR_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# MetaQA dataset (HuggingFace mirror with canonical vanilla layout)
# ---------------------------------------------------------------------------
HF_REPO = "camazlucas/MetaQA"
KB_FILE = "kb/kb.txt"
HOPS = (1, 2, 3)
SPLITS = ("train", "dev", "test")


def qa_remote_path(hop: int, split: str) -> str:
    return f"{hop}-hop/vanilla/qa_{split}.txt"


# The 9 WikiMovies KB relations (head is always a Movie).
RELATIONS = [
    "directed_by",
    "written_by",
    "starred_actors",
    "release_year",
    "in_language",
    "has_tags",
    "has_genre",
    "has_imdb_rating",
    "has_imdb_votes",
]

# Coarse node typing: a node is a Movie if it ever appears as a triple head;
# otherwise it is typed by the relation it is the object of.
RELATION_TO_TAIL_KIND = {
    "directed_by": "Director",
    "written_by": "Writer",
    "starred_actors": "Actor",
    "release_year": "Year",
    "in_language": "Language",
    "has_tags": "Tag",
    "has_genre": "Genre",
    "has_imdb_rating": "Rating",
    "has_imdb_votes": "Votes",
}

# ---------------------------------------------------------------------------
# Experiment defaults (overridable per script via argparse)
# ---------------------------------------------------------------------------
SMALL_MODEL = "Qwen/Qwen3-0.6B"       # causal decoder; default small model
SMALL_MODEL_SEQ2SEQ = "google/flan-t5-base"  # ~250M seq2seq baseline (already run)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_HOPS = 3                           # BFS cap for path finding
SELECTION_BUDGET = 3000                # examples per selection policy
SEEDS = [0, 1]

# Per-model-size SFT learning rate (scale-dependent — sft_train auto-picks unless
# --lr is given). Tiny/empty models need an aggressive LR to acquire the task
# format; large already-capable models need a gentle LR or FT degrades them
# (Qwen3-8B at 2e-4 fell BELOW its own zero-shot; 1e-4 fixed it).
SEQ2SEQ_LR = 1e-3
CAUSAL_LR_LARGE = 1e-4                  # used when hidden_size >= CAUSAL_LARGE_HIDDEN
CAUSAL_LR_SMALL = 2e-4                  # smaller causal models (e.g. Qwen3-0.6B)
CAUSAL_LARGE_HIDDEN = 2048             # Qwen3: 0.6B=1024 -> small; 1.7B+=2048+ -> large

# ---------------------------------------------------------------------------
# Spectral LQS — Local Quality Score (per-question local-subgraph spectral score).
# Independent signal track. Each question's topic entity is
# the seed of a bounded k-hop ego subgraph; LQS combines normalized spectral
# attributes of that subgraph's Laplacian. NOT mixed into the composite score.
# ---------------------------------------------------------------------------
LQS_K_HOP = 2                          # ego-subgraph radius
LQS_MAX_NODES = 250                    # node cap for bounded BFS
LQS_MAX_VISITS = 60000                 # BFS frontier-expansion budget (hub guard)
LQS_WEIGHTS = (0.5, 0.3, 0.2)          # (alpha, beta, gamma) for (lambda2, 1/Kf, H)
LQS_PCTL = (1.0, 99.0)                 # percentile clip for [0,1] min-max normalization


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, QA_DIR, RESULTS_DIR, ALIGN_DIR,
              ANALYSIS_DIR, SELECTION_DIR, RUNS_DIR, EXECUTOR_DIR):
        d.mkdir(parents=True, exist_ok=True)
