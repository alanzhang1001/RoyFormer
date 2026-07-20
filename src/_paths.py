"""Central path anchors for the CESFormer repository.

Every script lives under ``src/`` but reads data and writes results/artifacts
relative to the repository root. Importing these constants keeps the pipeline
runnable no matter what the current working directory is.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Inputs
DATA_DIR = REPO_ROOT / "data"
SIMULATED_DIR = DATA_DIR / "simulated"
RAW_DIR = DATA_DIR / "raw"
REAL_DIR = DATA_DIR / "processed"

# Experiment results
RESULTS_DIR = REPO_ROOT / "results"
TRAIN_LOGS_DIR = RESULTS_DIR / "train_logs"
EVALUATION_OUTPUTS_DIR = RESULTS_DIR / "evaluation_outputs"
EXPERIMENT_OUTPUTS_DIR = RESULTS_DIR / "experiment_outputs"
REAL_EXPERIMENT_OUTPUTS_DIR = RESULTS_DIR / "real_experiment_outputs"

# Training artifacts (model weights / checkpoints)
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
MODELS_DIR = ARTIFACTS_DIR / "models"

# Directory holding the training/runner scripts (for subprocess sibling calls)
SRC_DIR = Path(__file__).resolve().parent
