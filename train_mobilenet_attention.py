"""Train MobileNet + Attention 1D model. Same outputs as train.py --architecture mobilenet_attention."""

from train_core import run_main_fixed_architecture

if __name__ == "__main__":
    run_main_fixed_architecture("mobilenet_attention")
