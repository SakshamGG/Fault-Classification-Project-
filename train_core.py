"""
Shared training pipeline for bearing fault models. Used by train.py and train_<arch>.py scripts.
"""

import os
import sys

# Ensure this directory is on sys.path when the module is imported from any CWD.
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

import argparse
from datetime import datetime
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize

from dataset import train_test_split_and_scale, create_dataloaders
from model import ARCHITECTURES, build_model
from utils import build_dataset_from_directory


def set_seed(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


def plot_training_loss(loss_history: List[float], run_dir: str, arch_tag: str) -> None:
    epochs = np.arange(1, len(loss_history) + 1)
    plt.figure()
    plt.plot(epochs, loss_history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title(f"Training Loss vs Epochs ({arch_tag})")
    plt.grid(True)
    plt.tight_layout()
    output_path = os.path.join(run_dir, f"loss_curve_{arch_tag}.png")
    plt.savefig(output_path)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    run_dir: str,
    arch_tag: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    im = plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix ({arch_tag})")
    plt.colorbar(im, fraction=0.046, pad=0.04)

    classes = ["HB", "BF", "IRF", "ORF", "CF"]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    output_path = os.path.join(run_dir, f"confusion_matrix_{arch_tag}.png")
    plt.savefig(output_path)
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    run_dir: str,
    class_names: List[str],
    arch_tag: str,
) -> None:
    n_classes = y_score.shape[1]
    classes = list(range(n_classes))
    y_true_bin = label_binarize(y_true, classes=classes)

    if y_true_bin.ndim == 1:
        y_true_bin = y_true_bin.reshape(-1, 1)

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")

    for i in range(n_classes):
        if np.sum(y_true_bin[:, i]) == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        label = class_names[i] if i < len(class_names) else f"Class {i}"
        plt.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC={roc_auc:.3f})")

    if y_true_bin.size > 0:
        fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
        roc_auc_micro = auc(fpr_micro, tpr_micro)
        plt.plot(
            fpr_micro,
            tpr_micro,
            linewidth=3,
            linestyle=":",
            label=f"micro-average (AUC={roc_auc_micro:.3f})",
        )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC One-vs-Rest ({arch_tag})")
    plt.legend(loc="lower right", fontsize="small")
    plt.tight_layout()

    output_path = os.path.join(run_dir, f"roc_curve_{arch_tag}.png")
    plt.savefig(output_path)
    plt.close()


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    run_dir: str,
    arch_tag: str,
) -> float:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(probs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.append(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_score = np.vstack(all_probs) if len(all_probs) > 0 else np.zeros((0, 0))

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    print(f"Test Accuracy:  {acc * 100:.2f}%")
    print(f"Precision (macro): {precision:.4f}")
    print(f"Recall (macro):    {recall:.4f}")
    print(f"F1-score (macro):  {f1:.4f}")

    plot_confusion_matrix(y_true, y_pred, run_dir=run_dir, arch_tag=arch_tag)

    class_names = ["HB", "BF", "IRF", "ORF", "CF"]
    if y_score.shape[1] > 0:
        plot_roc_curve(
            y_true,
            y_score,
            run_dir=run_dir,
            class_names=class_names,
            arch_tag=arch_tag,
        )

    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    report_path = os.path.join(run_dir, f"classification_report_{arch_tag}.txt")
    with open(report_path, "w") as f:
        f.write(report)

    return acc


def add_common_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data_dir",
        type=str,
        default=".",
        help="Root directory containing .mat files (scanned recursively).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for DataLoader.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for Adam optimizer.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of worker processes for DataLoader.",
    )


def parse_args_unified() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bearing fault detection: choose architecture or train all models."
    )
    add_common_training_args(parser)
    parser.add_argument(
        "--architecture",
        type=str,
        default="1dcnn",
        choices=list(ARCHITECTURES),
        help="Model backbone: 1dcnn, resnet, resnext, efficientnet, mobilenet.",
    )
    parser.add_argument(
        "--all_models",
        action="store_true",
        help="Train every architecture; each gets output/<arch>_<timestamp>/.",
    )
    return parser.parse_args()


def parse_args_for_fixed_arch(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    add_common_training_args(parser)
    return parser.parse_args()


def run_training_for_architecture(
    architecture: str,
    args: argparse.Namespace,
    device: torch.device,
    train_loader,
    test_loader,
    n_segments: int,
    seg_len: int,
    timestamp: str,
) -> None:
    arch_tag = architecture.lower()
    set_seed(42)

    run_dir = os.path.join("output", f"{arch_tag}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n=== Architecture: {arch_tag}  ->  {run_dir} ===\n")

    model = build_model(arch_tag, num_classes=5).to(device)
    if arch_tag in ("hybrid_resnext_mobilenet_attention", "hybrid"):
        class_weights = torch.tensor([1.0, 1.5, 2.0, 1.5, 1.0]).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    loss_history: List[float] = []
    for epoch in range(1, args.epochs + 1):
        epoch_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        loss_history.append(epoch_loss)
        print(f"[{arch_tag}] Epoch [{epoch}/{args.epochs}] - Loss: {epoch_loss:.4f}")

    plot_training_loss(loss_history, run_dir=run_dir, arch_tag=arch_tag)

    final_acc = evaluate(model, test_loader, device, run_dir=run_dir, arch_tag=arch_tag)

    model_path = os.path.join(run_dir, f"bearing_fault_model_{arch_tag}.pth")
    torch.save(model.state_dict(), model_path)

    log_path = os.path.join(run_dir, f"training_log_{arch_tag}.txt")
    with open(log_path, "w") as f:
        f.write(f"Architecture: {arch_tag}\n")
        f.write(f"Dataset size (segments): {n_segments}\n")
        f.write(f"Segment length: {seg_len}\n")
        f.write(f"Number of epochs: {args.epochs}\n")
        f.write(f"Learning rate: {args.lr}\n")
        f.write("Optimizer: Adam\n")
        f.write(f"Final test accuracy: {final_acc:.4f}\n")
        f.write("Training loss per epoch:\n")
        for idx, loss in enumerate(loss_history, start=1):
            f.write(f"  Epoch {idx}: {loss:.6f}\n")


def run_main_unified() -> None:
    args = parse_args_unified()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    os.makedirs("output", exist_ok=True)
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

    data_dir = os.path.abspath(args.data_dir)
    print(f"Building dataset from directory: {data_dir}")

    # overlap increased from 0.5 to 0.75 to support larger hybrid model
    X, y = build_dataset_from_directory(data_dir, window_size=2048, overlap=0.75)
    print(f"Total segments: {X.shape[0]}, Segment length: {X.shape[1]}")

    X_train, X_test, y_train, y_test, _ = train_test_split_and_scale(
        X, y, test_size=0.2, random_state=42
    )

    train_loader, test_loader = create_dataloaders(
        X_train,
        X_test,
        y_train,
        y_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    if args.all_models:
        arch_list = list(ARCHITECTURES)
    else:
        arch_list = [args.architecture]

    for arch in arch_list:
        run_training_for_architecture(
            architecture=arch,
            args=args,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            n_segments=X.shape[0],
            seg_len=X.shape[1],
            timestamp=timestamp,
        )


def run_main_fixed_architecture(architecture: str) -> None:
    arch = architecture.lower()
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}. Use one of {ARCHITECTURES}.")

    args = parse_args_for_fixed_arch(
        description=f"Train bearing fault model: {arch} (1D backbone)."
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    os.makedirs("output", exist_ok=True)
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")

    data_dir = os.path.abspath(args.data_dir)
    print(f"Building dataset from directory: {data_dir}")

    # overlap increased from 0.5 to 0.75 to support larger hybrid model
    X, y = build_dataset_from_directory(data_dir, window_size=2048, overlap=0.75)
    print(f"Total segments: {X.shape[0]}, Segment length: {X.shape[1]}")

    X_train, X_test, y_train, y_test, _ = train_test_split_and_scale(
        X, y, test_size=0.2, random_state=42
    )

    train_loader, test_loader = create_dataloaders(
        X_train,
        X_test,
        y_train,
        y_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    run_training_for_architecture(
        architecture=arch,
        args=args,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        n_segments=X.shape[0],
        seg_len=X.shape[1],
        timestamp=timestamp,
    )
