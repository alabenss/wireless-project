"""Load, verify, split, and preprocess the RadioML RML2016.10a dataset.

The public interface is intentionally compatible with the Week 10 notebook and
baseline.py:

    data, metadata = load_dataset()
    prepared = prepare_dataset(data, metadata, metrics_dir)

By default, prepare_dataset returns VT-CNN2-ready arrays with shape
(N, 2, 128, 1). Use normalization="l2_per_frame" to run the documented
per-frame L2-normalization alternative.
"""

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


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
SEED = 42

ARCHIVE_NAME = "RML2016.10a.tar.bz2"
PICKLE_NAMES = (
    "RML2016.10a_dict.pkl",
    "RML2016.10a_dict_optimized.pkl",
)

EXPECTED_LABEL_COUNT = 11
EXPECTED_SNRS = tuple(range(-20, 20, 2))
EXPECTED_SAMPLES_PER_GROUP = 1000
FRAME_SHAPE = (2, 128)
DEFAULT_SPLIT = (0.70, 0.15, 0.15)
DEFAULT_EPSILON = 1e-8


# ---------------------------------------------------------------------------
# Small internal helpers
# ---------------------------------------------------------------------------

def _sha256_file(path):
    """Return the SHA-256 checksum of a file without loading it into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, payload):
    """Write human-readable JSON, including a final newline."""
    Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _normalise_dataset_key(key):
    """Normalize a RadioML dictionary key to (str modulation, int SNR)."""
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError(
            "Every dataset key must be a (modulation_name, snr_db) tuple."
        )

    name, snr = key

    if isinstance(name, bytes):
        try:
            name = name.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid non-ASCII modulation label: {name!r}") from exc

    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid modulation label: {name!r}")

    try:
        snr = int(snr)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid SNR value in dataset key: {key!r}") from exc

    return name.strip(), snr


def _validate_split_fractions(train_fraction, validation_fraction, test_fraction):
    """Validate and return the requested split fractions."""
    fractions = np.asarray(
        [train_fraction, validation_fraction, test_fraction],
        dtype=np.float64,
    )

    if not np.isfinite(fractions).all():
        raise ValueError("Split fractions must be finite numbers.")

    if np.any(fractions <= 0):
        raise ValueError("Training, validation, and test fractions must be positive.")

    if not np.isclose(fractions.sum(), 1.0, atol=1e-8):
        raise ValueError(
            "Split fractions must sum to 1.0 "
            f"(received {fractions.sum():.8f})."
        )

    return tuple(float(value) for value in fractions)


# ---------------------------------------------------------------------------
# Dataset extraction and loading
# ---------------------------------------------------------------------------

def extract_dataset(archive_path):
    """Extract the recognized RadioML pickle from a .tar.bz2 archive.

    Only the expected pickle basename is written. The archive member's
    directory path is not used as an extraction destination.
    """
    archive_path = Path(archive_path).resolve()

    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")

    with tarfile.open(archive_path, "r:bz2") as archive:
        for member in archive:
            member_name = Path(member.name).name

            if not member.isfile() or member_name not in PICKLE_NAMES:
                continue

            destination = archive_path.with_name(member_name)
            source = archive.extractfile(member)

            if source is None:
                raise OSError(f"Could not read archive member: {member.name}")

            temporary_path = None

            try:
                with source, NamedTemporaryFile(
                    dir=destination.parent,
                    suffix=".part",
                    delete=False,
                ) as output:
                    temporary_path = Path(output.name)
                    shutil.copyfileobj(source, output)

                temporary_path.replace(destination)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

            return destination

    raise FileNotFoundError(
        f"No recognized RadioML pickle ({', '.join(PICKLE_NAMES)}) "
        f"was found in {archive_path}."
    )


def load_dataset(root=ROOT, dataset_path=None):
    """Load and strictly verify the local RadioML RML2016.10a dataset.

    Parameters
    ----------
    root : str or pathlib.Path
        Project directory used for automatic dataset discovery.
    dataset_path : str or pathlib.Path or None
        Optional explicit path to the archive or extracted pickle.

    Returns
    -------
    data : dict
        Dictionary mapping (modulation, SNR in dB) to float32 arrays with
        shape (1000, 2, 128). The two channels are I and Q.
    metadata : dict
        File provenance, checksums, labels, SNR levels, and dataset dimensions.
    """
    root = Path(root).resolve()

    if dataset_path is None:
        candidates = [
            folder / name
            for name in (*PICKLE_NAMES, ARCHIVE_NAME)
            for folder in (root / "dataset", root)
        ]
        dataset_path = next(
            (path for path in candidates if path.is_file()),
            None,
        )

        if dataset_path is None:
            raise FileNotFoundError(
                f"Put {ARCHIVE_NAME} or a recognized RadioML pickle in "
                f"{root / 'dataset'} or {root}."
            )

    source_path = Path(dataset_path).resolve()

    if not source_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source_path}")

    # Hash the supplied input before extraction/loading. This identifies the
    # exact archive or pickle used in the experiment.
    input_sha256 = _sha256_file(source_path)

    if source_path.name.endswith(".tar.bz2"):
        pickle_path = extract_dataset(source_path)
    else:
        pickle_path = source_path

    # Pickle files can execute code when loaded. Only load a dataset obtained
    # from a trusted source; record its checksum so the exact file is auditable.
    with pickle_path.open("rb") as stream:
        raw_data = pickle.load(stream, encoding="latin1")

    if not isinstance(raw_data, dict):
        raise ValueError(
            "Expected a dictionary keyed by (modulation, SNR) pairs."
        )

    data = {}
    for raw_key, samples in raw_data.items():
        key = _normalise_dataset_key(raw_key)

        if key in data:
            raise ValueError(f"Duplicate dataset key after normalization: {key}")

        if not isinstance(samples, np.ndarray):
            raise TypeError(f"{key}: expected a NumPy array.")

        if samples.shape != (EXPECTED_SAMPLES_PER_GROUP, *FRAME_SHAPE):
            raise ValueError(
                f"{key}: expected shape "
                f"({EXPECTED_SAMPLES_PER_GROUP}, 2, 128), got {samples.shape}."
            )

        if samples.dtype != np.float32:
            raise TypeError(
                f"{key}: expected float32 samples, got {samples.dtype}."
            )

        if not np.isfinite(samples).all():
            raise ValueError(f"{key}: samples contain NaN or infinite values.")

        data[key] = samples

    labels = sorted({name for name, _ in data})
    snrs = sorted({snr for _, snr in data})
    expected_keys = {
        (name, snr)
        for name in labels
        for snr in EXPECTED_SNRS
    }

    if len(labels) != EXPECTED_LABEL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_LABEL_COUNT} modulation classes, "
            f"found {len(labels)}: {labels}"
        )

    if tuple(snrs) != EXPECTED_SNRS:
        raise ValueError(
            f"Expected SNR levels {list(EXPECTED_SNRS)}, found {snrs}."
        )

    if set(data) != expected_keys:
        missing = sorted(expected_keys - set(data))
        unexpected = sorted(set(data) - expected_keys)
        raise ValueError(
            "Dataset must contain all 220 modulation/SNR combinations. "
            f"Missing: {missing[:5]}; unexpected: {unexpected[:5]}."
        )

    total_examples = sum(len(samples) for samples in data.values())

    metadata = {
        "source": "https://www.deepsig.ai/datasets/",
        "input_file": (
            str(source_path.relative_to(root))
            if source_path.is_relative_to(root)
            else source_path.name
        ),
        "input_bytes": source_path.stat().st_size,
        "input_sha256": input_sha256,
        "pickle_file": pickle_path.name,
        "pickle_bytes": pickle_path.stat().st_size,
        "pickle_sha256": _sha256_file(pickle_path),
        "labels": labels,
        "snrs_db": snrs,
        "num_classes": len(labels),
        "num_snr_levels": len(snrs),
        "num_modulation_snr_groups": len(data),
        "examples_per_group": EXPECTED_SAMPLES_PER_GROUP,
        "num_examples": total_examples,
        "frame_shape": list(FRAME_SHAPE),
        "signal_dtype": "float32",
        "channel_order": ["I", "Q"],
    }

    # If the extracted pickle has its original archive next to it, record that
    # archive too. This is useful when the pickle was supplied directly.
    if source_path == pickle_path:
        adjacent_archive = pickle_path.with_name(ARCHIVE_NAME)
        if adjacent_archive.is_file():
            metadata["adjacent_archive_sha256"] = _sha256_file(adjacent_archive)
            metadata["adjacent_archive_bytes"] = adjacent_archive.stat().st_size

    return data, metadata


# ---------------------------------------------------------------------------
# Label encoding and aligned signal representation
# ---------------------------------------------------------------------------

def encode_dataset(data):
    """Return aligned signals, integer class IDs, SNR values, and class mapping.

    Frames are ordered by modulation name and then SNR. Each signal remains
    in its original real-valued I/Q representation with shape (N, 2, 128).
    """
    if not isinstance(data, dict) or not data:
        raise ValueError("data must be a non-empty RadioML dictionary.")

    normalized_data = {}
    for raw_key, samples in data.items():
        key = _normalise_dataset_key(raw_key)

        if key in normalized_data:
            raise ValueError(f"Duplicate dataset key after normalization: {key}")

        if not isinstance(samples, np.ndarray):
            raise TypeError(f"{key}: expected a NumPy array.")

        if samples.ndim != 3 or samples.shape[1:] != FRAME_SHAPE:
            raise ValueError(
                f"{key}: expected an array with shape (frames, 2, 128), "
                f"got {samples.shape}."
            )

        if samples.dtype != np.float32:
            raise TypeError(f"{key}: expected float32, got {samples.dtype}.")

        if len(samples) == 0:
            raise ValueError(f"{key}: group contains no observations.")

        if not np.isfinite(samples).all():
            raise ValueError(f"{key}: samples contain NaN or infinite values.")

        normalized_data[key] = samples

    labels = sorted({name for name, _ in normalized_data})
    snrs = sorted({snr for _, snr in normalized_data})
    mapping = {name: index for index, name in enumerate(labels)}

    groups = [(name, snr) for name in labels for snr in snrs]
    missing_groups = [key for key in groups if key not in normalized_data]

    if missing_groups:
        raise ValueError(
            "Cannot encode an incomplete class/SNR grid. "
            f"Missing groups: {missing_groups[:5]}."
        )

    sizes = [len(normalized_data[key]) for key in groups]
    signals = np.concatenate(
        [normalized_data[key] for key in groups],
        axis=0,
    ).astype(np.float32, copy=False)

    targets = np.repeat(
        [mapping[name] for name, _ in groups],
        sizes,
    ).astype(np.int64)

    levels = np.repeat(
        [snr for _, snr in groups],
        sizes,
    ).astype(np.int16)

    if not (len(signals) == len(targets) == len(levels)):
        raise RuntimeError("Signal, label, and SNR arrays are not aligned.")

    if signals.shape[1:] != FRAME_SHAPE:
        raise RuntimeError(f"Unexpected encoded signal shape: {signals.shape}")

    return signals, targets, levels, mapping


# ---------------------------------------------------------------------------
# Leakage-free stratified splitting
# ---------------------------------------------------------------------------

def split_dataset(
    targets,
    levels,
    train_fraction=DEFAULT_SPLIT[0],
    validation_fraction=DEFAULT_SPLIT[1],
    test_fraction=DEFAULT_SPLIT[2],
    seed=SEED,
):
    """Create reproducible train/validation/test indices stratified by class+SNR.

    Returns
    -------
    indices : tuple
        (train_indices, validation_indices, test_indices)
    counts : ndarray
        Shape (3, number_of_class_SNR_groups), with one column per stratum.
        Strata are ordered lexicographically by class ID and then SNR.
    """
    targets = np.asarray(targets)
    levels = np.asarray(levels)

    if targets.ndim != 1 or levels.ndim != 1:
        raise ValueError("targets and levels must both be one-dimensional.")

    if len(targets) != len(levels):
        raise ValueError("targets and levels must have the same length.")

    if len(targets) == 0:
        raise ValueError("Cannot split an empty dataset.")

    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("targets must contain integer class IDs.")

    if not np.issubdtype(levels.dtype, np.integer):
        raise TypeError("levels must contain integer SNR values in dB.")

    train_fraction, validation_fraction, test_fraction = (
        _validate_split_fractions(
            train_fraction,
            validation_fraction,
            test_fraction,
        )
    )

    # A stratum is the joint modulation-class/SNR pair. This preserves both
    # dimensions of the dataset distribution in all three subsets.
    pairs = np.column_stack((targets, levels))
    group_values, strata = np.unique(
        pairs,
        axis=0,
        return_inverse=True,
    )

    full_counts = np.bincount(strata, minlength=len(group_values))

    if np.any(full_counts < 3):
        raise ValueError(
            "Every class/SNR stratum needs at least three observations "
            "to be represented in all three splits."
        )

    all_indices = np.arange(len(targets))

    try:
        train_indices, remaining_indices = train_test_split(
            all_indices,
            test_size=validation_fraction + test_fraction,
            stratify=strata,
            random_state=int(seed),
        )

        # Divide the remaining portion according to the requested relative
        # validation/test proportions. With 70/15/15 this is an equal split.
        relative_test_fraction = test_fraction / (
            validation_fraction + test_fraction
        )

        validation_indices, test_indices = train_test_split(
            remaining_indices,
            test_size=relative_test_fraction,
            stratify=strata[remaining_indices],
            random_state=int(seed),
        )
    except ValueError as exc:
        raise ValueError(
            "Stratified splitting failed. Check the number of examples in "
            "each modulation/SNR group and the requested split fractions. "
            f"Original error: {exc}"
        ) from exc

    indices = (
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(validation_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
    )

    # Check that each observation occurs exactly once across the three splits.
    concatenated = np.concatenate(indices)
    if (
        len(concatenated) != len(targets)
        or not np.array_equal(np.sort(concatenated), all_indices)
    ):
        raise RuntimeError(
            "Split integrity failure: indices overlap or omit observations."
        )

    # Explicit pairwise overlap checks make the leakage test easy to audit.
    if (
        np.intersect1d(indices[0], indices[1]).size
        or np.intersect1d(indices[0], indices[2]).size
        or np.intersect1d(indices[1], indices[2]).size
    ):
        raise RuntimeError("Data leakage detected: split indices overlap.")

    counts = np.stack(
        [
            np.bincount(strata[part], minlength=len(group_values))
            for part in indices
        ],
        axis=0,
    )

    if not np.array_equal(counts.sum(axis=0), full_counts):
        raise RuntimeError(
            "Split distribution check failed: group counts do not add up."
        )

    return indices, counts


# ---------------------------------------------------------------------------
# I/Q normalization
# ---------------------------------------------------------------------------

def _fit_channel_standardization(training_signals, epsilon=DEFAULT_EPSILON):
    """Fit separate I and Q mean/std using training frames only."""
    mean = np.mean(
        training_signals,
        axis=(0, 2),
        keepdims=True,
        dtype=np.float64,
    )
    std = np.std(
        training_signals,
        axis=(0, 2),
        keepdims=True,
        dtype=np.float64,
    )

    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Could not calculate finite training normalization stats.")

    # Avoid division by zero for a constant channel.
    std = np.maximum(std, float(epsilon))

    return mean.astype(np.float32), std.astype(np.float32)


def _apply_channel_standardization(signals, mean, std):
    """Apply training-fitted channel-wise standardization."""
    return (signals - mean) / std


def _apply_l2_per_frame(signals, epsilon=DEFAULT_EPSILON):
    """Normalize each I/Q frame by its own joint L2 norm.

    This transform has no dataset-fitted parameters. Each frame is normalized
    independently; no statistics are estimated from validation or test sets.
    """
    squared_norm = np.sum(
        np.square(signals, dtype=np.float64),
        axis=(1, 2),
        keepdims=True,
    )
    norms = np.sqrt(squared_norm)
    norms = np.maximum(norms, float(epsilon))

    return (signals / norms).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Complete preprocessing pipeline
# ---------------------------------------------------------------------------

def prepare_dataset(
    data,
    metadata,
    metrics_dir,
    normalization="standardization",
    train_fraction=DEFAULT_SPLIT[0],
    validation_fraction=DEFAULT_SPLIT[1],
    test_fraction=DEFAULT_SPLIT[2],
    seed=SEED,
    add_channel_dim=True,
    epsilon=DEFAULT_EPSILON,
):
    """Encode, split, normalize, validate, and save preprocessing artifacts.

    Parameters
    ----------
    data : dict
        Dictionary returned by load_dataset().
    metadata : dict
        Provenance dictionary returned by load_dataset().
    metrics_dir : str or pathlib.Path
        Directory in which reproducibility artifacts are saved.
    normalization : str
        "standardization" (default) or "l2_per_frame".
    train_fraction, validation_fraction, test_fraction : float
        Dataset split ratios. Defaults to 70/15/15.
    seed : int
        Random seed used for the stratified split.
    add_channel_dim : bool
        If True, append a singleton channel dimension for VT-CNN2, producing
        (N, 2, 128, 1). If False, return (N, 2, 128).
    epsilon : float
        Small positive lower bound used in normalization denominators.

    Returns
    -------
    tuple
        ((X_train, y_train, snr_train),
         (X_val, y_val, snr_val),
         (X_test, y_test, snr_test))

        X has shape (N, 2, 128, 1) by default, matching baseline.py.
    """
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive number.")

    normalization_aliases = {
        "standardization": "standardization",
        "channel_standardization": "standardization",
        "l2": "l2_per_frame",
        "l2_per_frame": "l2_per_frame",
    }

    if normalization not in normalization_aliases:
        raise ValueError(
            "normalization must be 'standardization' or 'l2_per_frame'."
        )

    normalization = normalization_aliases[normalization]

    signals, targets, levels, mapping = encode_dataset(data)

    if metadata:
        metadata_labels = metadata.get("labels")
        if metadata_labels is not None and list(metadata_labels) != list(mapping):
            raise ValueError(
                "Dataset labels do not match the labels recorded in metadata."
            )

        metadata_snrs = metadata.get("snrs_db")
        if metadata_snrs is not None and sorted(metadata_snrs) != sorted(
            np.unique(levels).tolist()
        ):
            raise ValueError(
                "Dataset SNR levels do not match the levels recorded in metadata."
            )

    indices, counts = split_dataset(
        targets,
        levels,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )

    train_indices, validation_indices, test_indices = indices

    # The official RML2016.10a distribution has exactly 1,000 observations in
    # every class/SNR group. Assert the expected 700/150/150 allocation.
    if all(len(samples) == EXPECTED_SAMPLES_PER_GROUP for samples in data.values()):
        expected_per_group = np.asarray(
            [
                round(EXPECTED_SAMPLES_PER_GROUP * train_fraction),
                round(EXPECTED_SAMPLES_PER_GROUP * validation_fraction),
                round(EXPECTED_SAMPLES_PER_GROUP * test_fraction),
            ],
            dtype=np.int64,
        )

        if not np.all(counts == expected_per_group[:, None]):
            raise RuntimeError(
                "The official RML2016.10a split did not produce the expected "
                "per-group allocation. "
                f"Expected {expected_per_group.tolist()}, got "
                f"{counts[:, 0].tolist()} for the first group."
            )

    # Fit global normalization statistics on training frames only.
    normalization_parameters = {
        "method": normalization,
        "epsilon": float(epsilon),
    }

    if normalization == "standardization":
        training_signals = signals[train_indices]
        mean, std = _fit_channel_standardization(
            training_signals,
            epsilon=epsilon,
        )
        del training_signals

        normalization_parameters.update(
            {
                "iq_mean": mean,
                "iq_std": std,
                "fitted_on": "training_subset_only",
            }
        )
    else:
        mean = None
        std = None
        normalization_parameters.update(
            {
                "fitted_on": "no_global_fit_each_frame_normalized_independently",
            }
        )

    prepared = []

    for split_name, part in zip(
        ("training", "validation", "test"),
        indices,
    ):
        raw_split = signals[part]

        if normalization == "standardization":
            normalized = _apply_channel_standardization(
                raw_split,
                mean,
                std,
            )
        else:
            normalized = _apply_l2_per_frame(
                raw_split,
                epsilon=epsilon,
            )

        normalized = np.asarray(normalized, dtype=np.float32)

        if not np.isfinite(normalized).all():
            raise ValueError(
                f"{split_name}: normalized signals contain NaN or infinite values."
            )

        if add_channel_dim:
            normalized = normalized[..., np.newaxis]

        expected_shape = (
            (len(part), 2, 128, 1)
            if add_channel_dim
            else (len(part), 2, 128)
        )

        if normalized.shape != expected_shape:
            raise RuntimeError(
                f"{split_name}: expected shape {expected_shape}, "
                f"got {normalized.shape}."
            )

        split_targets = targets[part]
        split_levels = levels[part]

        if len(normalized) != len(split_targets) or len(normalized) != len(split_levels):
            raise RuntimeError(
                f"{split_name}: signals, labels, and SNR metadata are misaligned."
            )

        prepared.append(
            (
                normalized,
                split_targets.copy(),
                split_levels.copy(),
            )
        )

    # -----------------------------------------------------------------------
    # Save reproducibility artifacts
    # -----------------------------------------------------------------------

    _write_json(
        metrics_dir / "dataset_provenance.json",
        metadata,
    )

    _write_json(
        metrics_dir / "class_mapping.json",
        mapping,
    )

    np.savez_compressed(
        metrics_dir / "data_split_indices.npz",
        train_idx=train_indices,
        val_idx=validation_indices,
        test_idx=test_indices,
        random_seed=np.asarray(seed, dtype=np.int64),
        train_fraction=np.asarray(train_fraction, dtype=np.float64),
        validation_fraction=np.asarray(validation_fraction, dtype=np.float64),
        test_fraction=np.asarray(test_fraction, dtype=np.float64),
    )

    normalization_file = metrics_dir / "iq_normalization_parameters.npz"

    if normalization == "standardization":
        np.savez_compressed(
            normalization_file,
            iq_mean=mean,
            iq_std=std,
            method=np.asarray(normalization),
            fitted_on=np.asarray("training_subset_only"),
            epsilon=np.asarray(epsilon, dtype=np.float64),
        )
    else:
        np.savez_compressed(
            normalization_file,
            method=np.asarray(normalization),
            fitted_on=np.asarray(
                "no_global_fit_each_frame_normalized_independently"
            ),
            epsilon=np.asarray(epsilon, dtype=np.float64),
        )

    # group_values uses the same sorted class-ID/SNR order as the count table.
    group_values = np.unique(
        np.column_stack((targets, levels)),
        axis=0,
    )

    with (metrics_dir / "split_distribution.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["Modulation", "Class_ID", "SNR_dB", "Training", "Validation", "Testing"]
        )

        for group_index, (class_id, snr) in enumerate(group_values):
            label = next(
                name for name, index in mapping.items() if index == int(class_id)
            )
            writer.writerow(
                [
                    label,
                    int(class_id),
                    int(snr),
                    int(counts[0, group_index]),
                    int(counts[1, group_index]),
                    int(counts[2, group_index]),
                ]
            )

    summary = {
        "dataset": "RadioML RML2016.10a",
        "num_examples": int(len(signals)),
        "num_classes": int(len(mapping)),
        "num_snr_levels": int(len(np.unique(levels))),
        "class_mapping": mapping,
        "snr_levels_db": [int(value) for value in np.unique(levels)],
        "original_signal_shape": [2, 128],
        "model_signal_shape": (
            [2, 128, 1] if add_channel_dim else [2, 128]
        ),
        "signal_dtype": "float32",
        "label_dtype": "int64",
        "snr_dtype": "int16",
        "split_ratios": {
            "training": train_fraction,
            "validation": validation_fraction,
            "test": test_fraction,
        },
        "split_counts": {
            "training": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "random_seed": int(seed),
        "stratification": "joint_modulation_class_and_snr",
        "normalization": normalization_parameters["method"],
        "normalization_fitted_on": normalization_parameters["fitted_on"],
        "epsilon": float(epsilon),
        "vt_cnn2_channel_dimension_added": bool(add_channel_dim),
        "split_indices_disjoint": True,
        "all_examples_assigned_once": True,
    }

    _write_json(
        metrics_dir / "preprocessing_summary.json",
        summary,
    )

    return tuple(prepared)
