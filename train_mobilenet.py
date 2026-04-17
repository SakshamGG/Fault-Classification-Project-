"""Train MobileNet-style 1D only. Same outputs as train.py --architecture mobilenet."""

from train_core import run_main_fixed_architecture

if __name__ == "__main__":
    run_main_fixed_architecture("mobilenet")
