"""Run the discrete structural search pipeline with an existing frozen GCN.

The discrete refiner has no trainable parameters. This entry point now runs the
same search/evaluation CLI as evaluation/evaluate_mcts_refiner.py. Stage-1 and
pretrained dynamics checkpoints are consumed without modification.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_mcts_refiner import main

if __name__ == "__main__":
    main()
