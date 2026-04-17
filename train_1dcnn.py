"""Train the baseline 1D CNN only. Same outputs as train.py --architecture 1dcnn."""

from train_core import run_main_fixed_architecture

if __name__ == "__main__":
    run_main_fixed_architecture("1dcnn")
