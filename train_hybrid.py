"""Train Hybrid ResNeXt + MobileNet + Attention 1D model. Same outputs as train.py --architecture hybrid_resnext_mobilenet_attention."""

from train_core import run_main_fixed_architecture

if __name__ == "__main__":
    run_main_fixed_architecture("hybrid_resnext_mobilenet_attention")
