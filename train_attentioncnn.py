"""Train AttentionCNN-1D only. Same outputs as train.py --architecture attentioncnn."""

from train_core import run_main_fixed_architecture

if __name__ == "__main__":
    run_main_fixed_architecture("attentioncnn")
