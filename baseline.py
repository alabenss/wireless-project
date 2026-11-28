"""Train and evaluate the Week 10 VT-CNN2 reference baseline."""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import tensorflow as tf

from radioml import ROOT, SEED, load_dataset, prepare_dataset


def build_model():
    """Build the assignment's reference VT-CNN2 for (2, 128, 1) I/Q frames."""
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(shape=(2, 128, 1)),
        layers.ZeroPadding2D((0, 2)),
        layers.Conv2D(256, (1, 3), activation="relu", kernel_initializer="glorot_uniform"),
        layers.Dropout(0.6),
        layers.ZeroPadding2D((0, 2)),
        layers.Conv2D(80, (2, 3), activation="relu", kernel_initializer="glorot_uniform"),
        layers.Dropout(0.6),
        layers.Flatten(),
        layers.Dense(256, activation="relu", kernel_initializer="he_normal"),
        layers.Dropout(0.6),
        layers.Dense(11, activation="softmax"),
    ], name="VT_CNN2")


def evaluate(model, test, names, batch_size, metrics_dir, figures_dir):
    """Score a selected checkpoint on held-out I/Q frames and save the evaluation."""
    signals, labels, snrs = test
    start = time.perf_counter()
    probabilities = model.predict(signals, batch_size=batch_size, verbose=1)
    inference_seconds = time.perf_counter() - start
    predicted = probabilities.argmax(axis=1)
    class_ids = np.arange(len(names))
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, labels=class_ids, average="macro", zero_division=0
    )

    # Group predictions by the recorded SNR after inference.
    snr_rows = []
    for snr in np.unique(snrs):
        mask = snrs == snr
        snr_rows.append((int(snr), int(mask.sum()), accuracy_score(labels[mask], predicted[mask])))
    with (metrics_dir / "accuracy_vs_snr.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["snr_db", "test_examples", "accuracy"])
        writer.writerows(snr_rows)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    ax.plot([row[0] for row in snr_rows], [100 * row[2] for row in snr_rows], marker="o")
    ax.set(xlabel="SNR (dB)", ylabel="Test accuracy (%)", ylim=(0, 100))
    ax.set_xticks(np.arange(-20, 20, 2))
    ax.grid(alpha=0.25)
    fig.savefig(figures_dir / "baseline_accuracy_vs_snr.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    matrices = {}
    for ax, snr in zip(axes.flat, (-10, 0, 10, 18)):
        mask = snrs == snr
        matrix = confusion_matrix(labels[mask], predicted[mask], labels=class_ids)
        matrices[str(snr)] = matrix.tolist()
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        heatmap = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        ax.set(title=f"{snr:+d} dB", xlabel="Predicted class", ylabel="True class")
        ax.set_xticks(class_ids, names, rotation=55, ha="right")
        ax.set_yticks(class_ids, names)
    fig.colorbar(heatmap, ax=axes, label="Fraction of true class", shrink=0.85)
    fig.savefig(figures_dir / "baseline_confusion_matrices.png", dpi=180)
    plt.close(fig)
    (metrics_dir / "confusion_matrices.json").write_text(
        json.dumps({"class_order": names, "counts_by_snr_db": matrices}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "test_examples": len(labels),
        "accuracy": accuracy_score(labels, predicted),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "test_prediction_seconds": inference_seconds,
    }


def train_baseline(prepared, metadata, output_dir=ROOT / "results", epochs=50, batch_size=1024):
    """Fit on training frames, select by validation loss, and score on test frames."""
    tf.keras.utils.set_random_seed(SEED)
    tf.keras.backend.set_image_data_format("channels_last")
    metrics_dir = output_dir / "metrics"
    models_dir = output_dir / "models"
    figures_dir = output_dir / "figures"
    for folder in (metrics_dir, models_dir, figures_dir):
        folder.mkdir(parents=True, exist_ok=True)

    train, validation, test = prepared
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    summary = []
    model.summary(print_fn=summary.append)
    (models_dir / "vt_cnn2_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    weights_path = models_dir / "vt_cnn2.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(weights_path), monitor="val_loss", save_best_only=True, save_weights_only=True
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(metrics_dir / "training_history.csv")),
    ]
    print(f"Training on {len(train[0]):,} frames. Batch size {batch_size}. Epoch limit {epochs}.", flush=True)
    start = time.perf_counter()
    history = model.fit(
        train[0], train[1], validation_data=validation[:2], batch_size=batch_size,
        epochs=epochs, callbacks=callbacks, verbose=2,
    ).history
    training_seconds = time.perf_counter() - start
    # Restore the lowest-validation-loss weights before the held-out evaluation.
    model.load_weights(weights_path)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    epoch_axis = np.arange(1, len(history["loss"]) + 1)
    ax.plot(epoch_axis, history["loss"], ".-", label="Training")
    ax.plot(epoch_axis, history["val_loss"], ".-", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Sparse categorical cross-entropy")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(figures_dir / "baseline_training_loss.png", dpi=180)
    plt.close(fig)

    results = evaluate(model, test, metadata["labels"], batch_size, metrics_dir, figures_dir)
    results.update({
        "parameters": model.count_params(),
        "training_seconds": training_seconds,
        "training_examples": len(train[0]),
        "validation_examples": len(validation[0]),
        "epochs_completed": len(history["loss"]),
        "epoch_limit": epochs,
        "best_validation_epoch": int(np.argmin(history["val_loss"])) + 1,
        "best_validation_loss": min(history["val_loss"]),
        "batch_size": batch_size,
        "seed": SEED,
        "tensorflow": tf.__version__,
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "dataset_sha256": metadata["input_sha256"],
    })
    (metrics_dir / "baseline_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Local RadioML archive or pickle")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    data, metadata = load_dataset(dataset_path=args.dataset)
    prepared = prepare_dataset(data, metadata, args.output_dir / "metrics")
    del data
    results = train_baseline(prepared, metadata, args.output_dir, args.epochs, args.batch_size)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
