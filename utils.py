import os
from typing import List, Tuple

import numpy as np
from scipy.io import loadmat


MAT_SIGNAL_KEY = "Data1_AI_1_Xaxis"


def find_mat_files(root_dir: str) -> List[str]:
    """Recursively find all .mat files under root_dir."""
    mat_files: List[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(".mat"):
                mat_files.append(os.path.join(dirpath, fname))
    mat_files.sort()
    return mat_files


def infer_label_from_filename(filename: str) -> int:
    """
    Infer label from filename according to the convention:
    - HB (Healthy Bearing) -> 0
    - BF (Ball Fault) -> 1
    - IRF (Inner Race Fault) -> 2
    - ORF (Outer Race Fault) -> 3
    - CF (Cage Fault) -> 4

    Filenames are expected to look like:
    CF_1500_6gms.mat, HB_1000_0gms.mat, IRF_1000_12gms.mat, ORF_2000_6gms.mat, BF_1500_0gms.mat
    Matching is case-insensitive and based on the prefix before the first underscore.
    """
    basename = os.path.basename(filename)
    stem, _ = os.path.splitext(basename)
    prefix = stem.split("_")[0].lower()

    mapping = {
        "hb": 0,   # Healthy Bearing
        "bf": 1,   # Ball Fault
        "irf": 2,  # Inner Race Fault
        "orf": 3,  # Outer Race Fault
        "cf": 4,   # Cage Fault
    }

    if prefix in mapping:
        return mapping[prefix]

    raise ValueError(f"Could not infer label from filename (unknown prefix '{prefix}') in: {filename}")


def load_signal_from_mat(path: str, key: str = MAT_SIGNAL_KEY) -> np.ndarray:
    """
    Load vibration signal from a .mat file.
    By default uses the key 'Data1_AI_1_Xaxis'.
    If that key is missing, falls back to the first 1D array-like entry.
    """
    data = loadmat(path)

    if key in data:
        sig = data[key].squeeze()
        return np.asarray(sig, dtype=np.float32)

    # Fallback: try to find a key that ends with '_Xaxis' or any 1D signal
    for k, v in data.items():
        if k.startswith("__"):
            continue
        arr = np.asarray(v).squeeze()
        if arr.ndim == 1:
            return arr.astype(np.float32)

    raise KeyError(f"No suitable 1D signal found in {path}")


def segment_signal(
    signal: np.ndarray, window_size: int = 2048, overlap: float = 0.75
) -> np.ndarray:
    """
    Segment a 1D signal into overlapping windows.

    Parameters
    ----------
    signal : np.ndarray
        1D vibration signal.
    window_size : int
        Length of each window.
    overlap : float
        Fractional overlap between consecutive windows (0-1).

    Returns
    -------
    np.ndarray
        Array of shape (num_segments, window_size).
    """
    if signal.ndim != 1:
        signal = signal.squeeze()

    step = int(window_size * (1 - overlap))
    if step <= 0:
        raise ValueError("Overlap too large, resulting step <= 0")

    segments: List[np.ndarray] = []
    for start in range(0, len(signal) - window_size + 1, step):
        end = start + window_size
        segments.append(signal[start:end])

    if not segments:
        return np.empty((0, window_size), dtype=np.float32)

    return np.stack(segments).astype(np.float32)


def build_dataset_from_directory(
    root_dir: str, window_size: int = 2048, overlap: float = 0.75
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scan root_dir for .mat files, load signals, segment, and create dataset arrays.

    Returns
    -------
    X : np.ndarray
        Segments, shape (N, window_size).
    y : np.ndarray
        Integer labels, shape (N,).
    """
    mat_files = find_mat_files(root_dir)
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found under {root_dir}")

    all_segments: List[np.ndarray] = []
    all_labels: List[int] = []

    for path in mat_files:
        try:
            label = infer_label_from_filename(path)
        except ValueError:
            # Skip files with unknown / unsupported fault types instead of failing.
            print(f"[WARN] Skipping file with unknown fault type: {path}")
            continue

        signal = load_signal_from_mat(path)
        segments = segment_signal(signal, window_size=window_size, overlap=overlap)
        if segments.size == 0:
            continue
        all_segments.append(segments)
        all_labels.append(np.full(len(segments), label, dtype=np.int64))

    if not all_segments:
        raise RuntimeError("No segments were created from the available .mat files.")

    X = np.concatenate(all_segments, axis=0)
    y = np.concatenate(all_labels, axis=0)

    return X, y

