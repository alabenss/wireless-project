"""Load local RadioML data and share one preprocessing pipeline."""

import csv
import hashlib
import json
import pickle
import shutil
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
SEED = 42
ARCHIVE_NAME = "RML2016.10a.tar.bz2"
PICKLE_NAMES = ("RML2016.10a_dict.pkl", "RML2016.10a_dict_optimized.pkl")


def extract_dataset(archive_path):
    """Extract just the dataset member into the archive directory."""
    with tarfile.open(archive_path, "r:bz2") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in PICKLE_NAMES:
                destination = archive_path.with_name(name)
                source = archive.extractfile(member)
                with source, NamedTemporaryFile(
                    dir=destination.parent, suffix=".part", delete=False
                ) as output:
                    temporary_path = Path(output.name)
                    try:
                        shutil.copyfileobj(source, output)
                        output.close()
                        temporary_path.replace(destination)
                    finally:
                        output.close()
                        temporary_path.unlink(missing_ok=True)
                return destination
    raise FileNotFoundError(f"No recognized RadioML pickle in {archive_path}")


def load_dataset(root=ROOT, dataset_path=None):
    """Load local RadioML frames and return them with their file provenance.

    With no explicit path, look in dataset/ and the project root. Prefer an
    existing recognized pickle so repeat runs can skip extraction. The returned
    dictionary maps (modulation, SNR in dB) to float32 arrays of shape
    (1000, 2, 128), where the second axis contains I and Q.
    """
    if dataset_path is None:
        candidates = [
            folder / name
            for name in (*PICKLE_NAMES, ARCHIVE_NAME)
            for folder in (root / "dataset", root)
        ]
        dataset_path = next((path for path in candidates if path.is_file()), None)
        if dataset_path is None:
            raise FileNotFoundError(f"Put {ARCHIVE_NAME} or a RadioML pickle in {root / 'dataset'} or {root}")

    source_path = Path(dataset_path).resolve()
    with source_path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    pickle_path = extract_dataset(source_path) if source_path.name.endswith(".tar.bz2") else source_path
    with pickle_path.open("rb") as stream:
        data = pickle.load(stream, encoding="latin1")

    if not isinstance(data, dict):
        raise ValueError("Expected a dictionary keyed by (modulation, SNR)")
    data = {
        (name.decode("ascii") if isinstance(name, bytes) else name, int(snr)): samples
        for (name, snr), samples in data.items()
    }
    labels = sorted({name for name, _ in data})
    snrs = list(range(-20, 20, 2))
    if len(labels) != 11 or set(data) != {(name, snr) for name in labels for snr in snrs}:
        raise ValueError("Expected all 220 combinations of 11 classes and 20 SNR levels")
    for key, samples in data.items():
        if samples.shape != (1000, 2, 128) or samples.dtype != np.float32:
            raise ValueError(f"{key}: expected a float32 array with shape (1000, 2, 128)")

    metadata = {
        "source": "https://www.deepsig.ai/datasets/",
        "input_file": str(source_path.relative_to(root)) if source_path.is_relative_to(root) else source_path.name,
        "input_bytes": source_path.stat().st_size,
        "input_sha256": checksum,
        "pickle_file": pickle_path.name,
        "pickle_bytes": pickle_path.stat().st_size,
        "labels": labels,
        "snrs_db": snrs,
    }
    if source_path == pickle_path:
        archive_path = pickle_path.with_name(ARCHIVE_NAME)
        if archive_path.is_file():
            with archive_path.open("rb") as stream:
                metadata["adjacent_archive_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            metadata["adjacent_archive_bytes"] = archive_path.stat().st_size
    return data, metadata


def encode_dataset(data):
    """Return aligned signals, class IDs, SNR values, and the class mapping.

    Sort by modulation name and then SNR so a saved index identifies the same
    frame when the same dataset is loaded again. Each row of the (N, 2, 128)
    signal array has one integer target and one SNR value in dB.
    """
    labels = sorted({name for name, _ in data})
    snrs = sorted({snr for _, snr in data})
    mapping = {name: index for index, name in enumerate(labels)}
    groups = [(name, snr) for name in labels for snr in snrs]
    sizes = [len(data[key]) for key in groups]
    signals = np.concatenate([data[key] for key in groups])
    targets = np.repeat([mapping[name] for name, _ in groups], sizes).astype(np.int64)
    levels = np.repeat([snr for _, snr in groups], sizes).astype(np.int16)
    return signals, targets, levels, mapping


def split_dataset(targets, levels):
    """Return (train, validation, test) index arrays and counts per stratum.

    Stratify by the joint (class ID, SNR) group, so each split keeps the same
    class and noise-level balance. The count table has one row per split and
    one column per group, ordered by class ID and then SNR.
    """
    snrs, snr_indices = np.unique(levels, return_inverse=True)
    strata = targets * len(snrs) + snr_indices
    # Keep 70% for training, then halve the remaining 30% for validation and test.
    train, remaining = train_test_split(
        np.arange(len(targets)), test_size=0.30, stratify=strata, random_state=SEED
    )
    val, test = train_test_split(
        remaining, test_size=0.50, stratify=strata[remaining], random_state=SEED
    )
    # Comparing with the full index range detects both overlaps and missing frames.
    if not np.array_equal(np.sort(np.concatenate([train, val, test])), np.arange(len(targets))):
        raise ValueError("Splits must cover each observation exactly once")
    counts = np.stack([np.bincount(strata[part], minlength=220) for part in (train, val, test)])
    if not np.all(counts == np.array([[700], [150], [150]])):
        raise ValueError("Each modulation/SNR group must contain 700/150/150 observations")
    return (train, val, test), counts


def prepare_dataset(data, metadata, metrics_dir):
    """Prepare (signals, class IDs, SNRs) for the train, validation, and test splits.

    Estimate separate I and Q means and standard deviations on training frames.
    Apply those same parameters to all splits and add the final input channel
    dimension. Save the file provenance, class mapping, split indices and
    counts, and normalization parameters in metrics_dir.
    """
    signals, targets, levels, mapping = encode_dataset(data)
    indices, counts = split_dataset(targets, levels)
    train_signals = signals[indices[0]]
    # Reduce over frames and sample positions, preserving separate I and Q values.
    mean = train_signals.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    std = train_signals.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    # Keep the denominator positive even if a channel has zero variance.
    std = np.maximum(std, 1e-8)
    del train_signals
    prepared = []
    for part in indices:
        normalized = (signals[part] - mean) / std
        if not np.isfinite(normalized).all():
            raise ValueError("Non-finite normalized signal")
        # The last axis is the Conv2D input channel. SNR stays as evaluation metadata.
        prepared.append((normalized[..., None], targets[part], levels[part]))

    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "dataset_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (metrics_dir / "class_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(metrics_dir / "data_split_indices.npz", train_idx=indices[0],
                        val_idx=indices[1], test_idx=indices[2], random_seed=SEED)
    np.savez_compressed(metrics_dir / "iq_normalization_parameters.npz", iq_mean=mean,
                        iq_std=std, method="channel-wise standardization", fitted_on="training_subset")
    with (metrics_dir / "split_distribution.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Modulation", "SNR_dB", "Training", "Validation", "Testing"])
        combinations = [(label, snr) for label in mapping for snr in metadata["snrs_db"]]
        for group, (label, snr) in enumerate(combinations):
            writer.writerow([label, snr, *counts[:, group]])
    return tuple(prepared)
