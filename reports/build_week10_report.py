"""Build the Week 10 report and speaking notes from saved experiment outputs."""

import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
REPORTS = ROOT / "reports"
BASELINE_PARAMETERS = 1_395_291
INK = colors.HexColor("#17242F")
BLUE = colors.HexColor("#164F68")
MUTED = colors.HexColor("#536372")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", fontName="Helvetica-Bold", fontSize=30,
                          leading=34, textColor=INK, spaceAfter=14))
styles.add(ParagraphStyle(name="ReportHeading", fontName="Helvetica-Bold", fontSize=22,
                          leading=26, textColor=INK, spaceAfter=13))
styles.add(ParagraphStyle(name="ReportBody", fontName="Helvetica", fontSize=10.5,
                          leading=15, textColor=INK, spaceAfter=9))
styles.add(ParagraphStyle(name="ReportCaption", parent=styles["ReportBody"], fontSize=8.5,
                          leading=11.5, textColor=MUTED, alignment=TA_CENTER, spaceBefore=5))
styles.add(ParagraphStyle(name="ReportMeta", fontName="Helvetica-Bold", fontSize=9,
                          leading=14, textColor=BLUE, spaceAfter=10))


def read_json(name):
    return json.loads((METRICS / name).read_text(encoding="utf-8"))


def table(rows, widths):
    styled = Table(rows, colWidths=widths, hAlign="LEFT")
    styled.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EDF4F7"), colors.white]),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return styled


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(51, 34, "Wireless Communication Networks and Systems  /  Week 10")
    canvas.drawRightString(A4[0] - 51, 34, str(doc.page))
    canvas.restoreState()


def strongest_confusion(labels, matrix):
    count, actual, predicted = max(
        (count, i, j)
        for i, row in enumerate(matrix)
        for j, count in enumerate(row)
        if i != j
    )
    return labels[actual], labels[predicted], count


def build_report():
    provenance = read_json("dataset_provenance.json")
    baseline_path = METRICS / "baseline_metrics.json"
    metrics = read_json(baseline_path.name) if baseline_path.is_file() else None
    comparison_path = METRICS / "normalization_validation_comparison.csv"
    l2_metrics = None
    if metrics and comparison_path.is_file():
        with comparison_path.open(encoding="utf-8", newline="") as stream:
            l2_metrics = next(
                (row for row in csv.DictReader(stream) if row["normalization"] == "Per-frame L2"),
                None,
            )
    recorded_snr = (-10, 0, 10, 18)
    story = []

    def add(text, style="ReportBody"):
        story.append(Paragraph(text, styles[style]))

    def page(title):
        story.append(PageBreak())
        add(title, "ReportHeading")

    def figure(filename, height, caption):
        path = FIGURES / filename
        width_px, height_px = ImageReader(str(path)).getSize()
        scale = min(490 / width_px, height / height_px)
        story.append(Image(str(path), width_px * scale, height_px * scale))
        add(caption, "ReportCaption")

    add("INTERMEDIATE ASSESSMENT  /  WEEK 10", "ReportMeta")
    add("Automatic Modulation Classification on RadioML", "ReportTitle")
    add("Wireless Communication Networks and Systems | Academic year 2026–2027")
    add("We study how the signal-to-noise ratio affects automatic modulation classification. "
        "The system uses short, complex baseband I/Q frames from RadioML RML2016.10a and "
        "assigns each frame to one of 11 modulation classes. The Week 10 experiment covers "
        "signal inspection, reproducible dataset preparation, and the reference VT-CNN2 baseline.")
    if metrics:
        add(f"The saved baseline reaches <b>{metrics['accuracy']:.2%} test accuracy</b> and "
            f"<b>{metrics['macro_f1']:.3f} macro-F1</b> across {metrics['test_examples']:,} held-out frames. "
            f"Validation loss selected epoch {metrics['best_validation_epoch']} of "
            f"{metrics['epochs_completed']} completed epochs.")
    else:
        add("The dataset structure, visualizations and split have been verified. Test metrics "
            "will be available after the saved VT-CNN2 checkpoint is evaluated.")
    story.append(table([
        ("Dataset characteristic", "Verified value"),
        ("Frames", "220,000"),
        ("Modulation classes", "11"),
        ("SNR levels", "20 levels from -20 to +18 dB in 2 dB steps"),
        ("Frames per class and SNR", "1,000"),
        ("Frame shape and dtype", "(2, 128), float32"),
        ("Extracted pickle", f"{provenance['pickle_file']} ({provenance['pickle_bytes']:,} bytes)"),
    ], [174, 316]))
    story.append(Spacer(1, 13))
    add("<b>Classes</b> " + ", ".join(provenance["labels"]) + ".")
    archive_hash = provenance.get("adjacent_archive_sha256")
    archive_bytes = provenance.get("adjacent_archive_bytes")
    if archive_hash:
        add(f"<b>Local archive</b> RML2016.10a.tar.bz2, {archive_bytes:,} bytes.<br/>"
            f"<b>SHA-256</b> {archive_hash}", "ReportBody")
    add(f"<b>Training input SHA-256</b> {provenance['input_sha256']}")
    add("DeepSig describes RadioML 2016.10a as a synthetic GNU Radio dataset [1]. The verified "
        "local input and its measured checksum are also recorded in <i>dataset_provenance.json</i>.")

    page("I and Q in the Time Domain")
    add("The in-phase component I and quadrature component Q represent a complex signal x[n] = I[n] + jQ[n]. "
        "Together they preserve amplitude and phase. The horizontal axis is sample index because a sample "
        "rate is unnecessary for this comparison.")
    figure("QPSK_time_domain_comparable.png", 402,
           "Figure 1. QPSK at four SNR values. Each row shows I, Q, and their overlay for one 128-sample frame.")
    add("The -10 dB frame shows strong fluctuations caused by noise. At higher SNR, changes in I and Q "
        "are easier to follow. The frames are separate examples, so the comparison illustrates changes in "
        "typical appearance across SNR rather than tracking the same transmitted pattern.")
    add("The notebook includes equivalent plots for BPSK, QPSK, 8PSK, QAM16, AM-DSB, and GFSK. "
        "A single short trace can reveal structure and amplitude changes while remaining ambiguous between classes.")

    page("Constellation Patterns Across SNR")
    add("Each scatter plot places Q on the vertical axis and I on the horizontal axis. We use 100 frames "
        "and 12,800 raw samples per condition. All four panels for a modulation share the same axis scale.")
    figure("six_modulations_constellation.png", 514,
           "Figure 2. Raw I/Q samples for six modulation classes at -10, 0, +10, and +18 dB.")
    add("Noise spreads the points in the I/Q plane and obscures modulation structure at low SNR. As SNR "
        "rises, amplitude and phase patterns become easier to see. These samples include transitions between "
        "symbols, so ideal symbol locations are only a guide when interpreting the plots.")

    page("FFT Magnitude and Spectral Shape")
    add("For each 128-sample frame, we apply a Hann window, compute a 128-point FFT and center the "
        "spectrum. We divide the magnitude by the window sum, average 100 magnitudes per condition, "
        "and express each curve in decibels relative to its own peak.")
    figure("six_modulations_fft.png", 505,
           "Figure 3. Mean FFT magnitude in dB relative to each panel peak. Frequency is in cycles per sample.")
    add("Noise flattens many low-SNR spectra. At higher SNR the occupied band is easier to distinguish, "
        "but BPSK and QPSK can still have similar spectral envelopes. A magnitude spectrum discards phase, "
        "so it cannot fully describe the differences between these modulation schemes.")

    page("Preprocessing and Reference Architecture")
    add("We sort the class names and assign IDs from 0 to 10. We stratify the data by the joint class/SNR "
        "label using seed 42. The saved split indices cover each frame exactly once.")
    story.append(table([
        ("Split", "Frames", "Per class and SNR", "Use"),
        ("Training   70%", "154,000", "700", "Fit model and I/Q normalization"),
        ("Validation   15%", "33,000", "150", "Select weights by validation loss"),
        ("Test   15%", "33,000", "150", "Evaluate saved checkpoint"),
    ], [101, 75, 108, 206]))
    story.append(Spacer(1, 11))
    add("Channel-wise standardization is the fixed reference for held-out test scoring. "
        "The choice prioritizes reaching a comparable validation loss with less training time. "
        "We select each variant's checkpoint by minimum validation loss and compare the variants on validation.")
    add("We fit separate I and Q means and standard deviations on the training split and apply them to all "
        "three splits. The model receives I/Q frames of shape (2, 128, 1). SNR is retained for analysis.")
    story.append(table([
        ("Stage", "Configuration", "Output"),
        ("Input", "Normalized I/Q frame", "2 × 128 × 1"),
        ("Conv2D 1", "Valid, 256 filters (1 × 3), ReLU, dropout 0.5", "2 × 126 × 256"),
        ("Conv2D 2", "Valid, 80 filters (2 × 3), ReLU, dropout 0.5", "1 × 124 × 80"),
        ("Flatten", "Flatten convolution features", "9,920"),
        ("Dense", "128 units, He normal, ReLU, dropout 0.5", "128"),
        ("Classifier", "11 classes, softmax", "11"),
    ], [92, 291, 107]))
    story.append(Spacer(1, 11))
    add("We use the course's Table 1 baseline with unpadded convolutions and 128 dense units [2]. "
        "The original RadioML example uses explicit zero-padding before both convolutions and 256 dense units [4].")
    add("Both convolutions use Glorot uniform initialization. Training uses Adam at 0.001, sparse "
        "categorical cross-entropy, and batches of 1,024. Early stopping monitors validation loss with patience 10.")

    page("Held Out Test Results and Cost")
    if metrics:
        with (METRICS / "accuracy_vs_snr.csv").open(encoding="utf-8", newline="") as stream:
            by_snr = {int(row["snr_db"]): float(row["accuracy"]) for row in csv.DictReader(stream)}
        story.append(table([
            ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
            (f"{metrics['accuracy']:.2%}", f"{metrics['macro_precision']:.3f}",
             f"{metrics['macro_recall']:.3f}", f"{metrics['macro_f1']:.3f}"),
        ], [122, 123, 122, 123]))
        figure("baseline_accuracy_vs_snr.png", 302,
               "Figure 4. Accuracy on 1,650 held-out frames at each of the 20 SNR levels.")
        add("Selected SNR results were " + ", ".join(
            f"{snr:+d} dB ({by_snr[snr]:.1%})" for snr in recorded_snr
        ) + ". Equal class and SNR counts give each stratum the same weight in the overall score.")
        if by_snr[0] - by_snr[-10] > 0.20 and abs(by_snr[18] - by_snr[0]) < 0.05:
            add("Most of the accuracy increase between -10 and +18 dB occurs by 0 dB. "
                "The scores at 0, +10, and +18 dB cluster within a few percentage points. "
                "Figure 5 shows an error that persists across those cleaner conditions.")
        with (METRICS / "training_history.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        last_epoch = history[-1]
        add(f"Validation loss reached {metrics['best_validation_loss']:.3f} at the selected checkpoint. "
            f"Final training and validation losses were {float(last_epoch['loss']):.3f} and "
            f"{float(last_epoch['val_loss']):.3f}. Dropout is active during training and disabled during "
            "validation, which can account for the slightly lower validation loss [6]. "
            "The late plateau leaves the effects of model capacity and dropout open.")
        add(f"The model has {metrics['parameters']:,} parameters. Training ran for {metrics['epochs_completed']} "
            f"epochs in {metrics['training_seconds'] / 60:.1f} minutes on {metrics['device']}. "
            f"Batched {metrics['device']} prediction for all {metrics['test_examples']:,} frames took "
            f"{metrics['test_prediction_seconds']:.2f} seconds at batch size {metrics['batch_size']:,}, "
            "including Keras overhead.")
        if l2_metrics:
            standard_seconds = metrics["training_seconds"] / metrics["epochs_completed"]
            l2_epochs = int(l2_metrics["epochs_completed"])
            l2_training_seconds = float(l2_metrics["training_seconds"])
            l2_seconds = l2_training_seconds / l2_epochs
            f1_difference = 100 * (float(l2_metrics["validation_macro_f1"]) - metrics["validation_macro_f1"])
            add(f"Training averaged {standard_seconds:.2f} s/epoch for standardization and "
                f"{l2_seconds:.2f} s/epoch for L2. L2 took {l2_training_seconds / 60:.1f} minutes on "
                f"{l2_metrics['device']}. The total-time difference mainly reflects "
                f"{metrics['epochs_completed']} versus {l2_epochs} epochs. On this split and seed, "
                f"L2's validation macro-F1 differed by {f1_difference:+.2f} percentage points.")
        if metrics["epochs_completed"] < 11:
            add("The run ended before the ten-epoch early stopping patience could be exhausted. "
                "Its results establish preliminary performance for the recorded training budget.")
    else:
        add("Test accuracy, macro precision, macro recall, macro-F1, timing and the 20-point SNR curve "
            "are available after the training notebook evaluates the saved weights. The reference model "
            f"has {BASELINE_PARAMETERS:,} trainable parameters.")

    page("Confusion Patterns and Limitations")
    if metrics:
        figure("baseline_confusion_matrices.png", 340,
               "Figure 5. Rows are true classes, columns are predictions, and each row covers 150 test frames.")
        confusion_data = read_json("confusion_matrices.json")
        rows = [("SNR", "True class", "Predicted class", "Count")]
        confusion_pairs = {}
        for snr in (-10, 18):
            actual, predicted, count = strongest_confusion(
                confusion_data["class_order"], confusion_data["counts_by_snr_db"][str(snr)]
            )
            rows.append((f"{snr:+d} dB", actual, predicted, f"{count} of 150"))
            confusion_pairs[snr] = (actual, predicted, count)
        story.append(table(rows, [82, 134, 155, 119]))
        story.append(Spacer(1, 9))
        high_actual, high_predicted, high_count = confusion_pairs[18]
        labels = confusion_data["class_order"]
        low_matrix = confusion_data["counts_by_snr_db"]["-10"]
        am_ssb_index = labels.index("AM-SSB")
        am_ssb_predictions = sum(row[am_ssb_index] for row in low_matrix)
        total_low = sum(map(sum, low_matrix))
        add(f"<b>AM-SSB bias at -10 dB.</b> AM-SSB accounts for {am_ssb_predictions:,} of "
            f"{total_low:,} predictions. The model may favor it when cues are weak. Noise-only inputs could test this hypothesis.")
        wbfm_row = confusion_data["counts_by_snr_db"]["18"][labels.index("WBFM")]
        wbfm_as_am = wbfm_row[labels.index("AM-DSB")]
        add(f"<b>WBFM and AM-DSB.</b> At +18 dB, {wbfm_as_am} of {sum(wbfm_row)} WBFM frames "
            "were predicted as AM-DSB. In speech pauses, weak amplitude or frequency changes leave "
            "carrier-like windows [3].")
        add("<b>QAM16 and QAM64.</b> A 128-sample frame spans about 16 symbol periods [5], "
            "giving sparse evidence about either constellation. Pulse shaping and channel distortion can blur the patterns.")
    else:
        add("The held-out SNR matrices will show which class pairs are confused most often at "
            "-10, 0, +10 and +18 dB. Noise masks phase and amplitude structure in the observed "
            "low-SNR frames, while similar spectra remain possible at high SNR.")
    add("RadioML is synthetic. Hardware, carrier offsets and channel conditions can change over-the-air "
        "I/Q, so measuring transfer requires external captures. The splits contain distinct frames. "
        "RadioML lacks stream IDs, so frames from the same generated stream may appear in different splits.")
    add('[1] DeepSig, <i>RadioML 2016.10A</i>. <link href="https://www.deepsig.ai/datasets/" color="#164F68">DeepSig datasets</link>.<br/>'
        '[2] AMC Semester Project brief, Sections 4.1–4.4 and Table 1.<br/>'
        '[3] T. J. O’Shea et al., <link href="https://arxiv.org/abs/1602.04105" color="#164F68">'
        '<i>Convolutional Radio Modulation Recognition Networks</i></link>, EANN, 2016.<br/>'
        '[4] <link href="https://github.com/radioML/examples/blob/master/modulation_recognition/'
        'RML2016.10a_VTCNN2_example.ipynb" color="#164F68">Original RadioML VT-CNN2 example</link>. '
        '[5] <link href="https://github.com/radioML/dataset/blob/master/transmitters.py" color="#164F68">'
        'RadioML transmitter code</link>.<br/>'
        '[6] <link href="https://keras.io/api/models/model_training_apis/" color="#164F68">'
        'Keras training and validation behavior</link>.',
        "ReportCaption")

    filename = "week10_progress_report.pdf" if metrics else "week10_progress_report_draft.pdf"
    doc = SimpleDocTemplate(str(REPORTS / filename), pagesize=A4, rightMargin=51,
                            leftMargin=51, topMargin=44, bottomMargin=52,
                            title="Automatic Modulation Classification on RadioML")
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)

    normalization_choice = ""
    l2_history_path = METRICS.parent / "l2_per_frame" / "metrics" / "training_history.csv"
    if l2_metrics and l2_history_path.is_file():
        with l2_history_path.open(encoding="utf-8", newline="") as stream:
            l2_history = list(csv.DictReader(stream))
        loss_target = 1.25
        standard_epoch, l2_epoch = (
            next(
                (epoch for epoch, row in enumerate(run_history, 1) if float(row["val_loss"]) <= loss_target),
                None,
            )
            for run_history in (history, l2_history)
        )
        if standard_epoch is not None and l2_epoch is not None and standard_epoch < l2_epoch and f1_difference > 0:
            normalization_choice = (
                "We compared channel-wise standardization and per-frame L2 on the validation set. "
                f"Standardization reached a validation loss of {loss_target:.2f} or lower in "
                f"{standard_epoch} epochs, compared with {l2_epoch} for L2. L2 improved validation "
                f"macro-F1 by {f1_difference:.2f} percentage points in this run, so we kept the "
                "faster-training standardization method as our baseline.\n\n"
            )

    score = (
        f"We selected the standardized checkpoint at epoch {metrics['best_validation_epoch']} "
        f"by validation loss. On the separate test set of {metrics['test_examples']:,} frames, "
        f"it achieved {metrics['accuracy']:.2%} accuracy and {metrics['macro_f1']:.2%} macro-F1. "
        f"Accuracy was {by_snr[-10]:.2%} at −10 dB and {by_snr[18]:.2%} at +18 dB. "
        f"At +18 dB, the largest error was {high_actual} predicted as {high_predicted}, which occurred "
        f"in {high_count} out of 150 cases for that true class."
        if metrics else "Present the measured scores and SNR curve once the held-out evaluation completes."
    )
    notes = f"""# Week 10 five-minute presentation

## 0:00–0:40 | Question and dataset

We ask how reliably a CNN can identify modulation from 128 complex I/Q samples and how accuracy changes with SNR. The receiver observes a short signal frame and must infer which modulation was used. RadioML RML2016.10a provides 220,000 frames across 11 classes and 20 SNR levels, from −20 to +18 dB. Every class and SNR combination contains 1,000 frames. That balance makes it possible to compare noise conditions without a change in class proportions.

## 0:40–1:35 | Signal evidence

Start with the QPSK time traces. I and Q are two coordinates for the same complex sample. Their relative changes carry amplitude and phase information. At −10 dB, noise weakens the visible pattern. With higher SNR, the signal's structure becomes easier to see. Move to one row of the constellation figure and point out that raw points include transitions between symbols. Then compare the BPSK and QPSK FFT magnitudes. Their envelopes can look similar because the magnitude spectrum discards phase. Each panel is normalized to its own peak so the comparison is about shape.

## 1:35–2:30 | Leakage control

We stratify on the class and the SNR together. Each group gives 700 training, 150 validation and 150 test frames. We verify that the indices do not overlap and save them with seed 42 so the same frames can be found again. We fit separate I and Q means and standard deviations using only training data. Applying those fixed values to validation and test makes the inputs comparable. Validation loss selects the checkpoint, and the test split measures its performance. Each test prediction is made from I/Q alone and grouped by SNR afterward.

## 2:30–3:15 | Reference model

VT-CNN2 uses two unpadded convolutions, a 128-unit dense layer and an 11-class softmax. It has {BASELINE_PARAMETERS:,} trainable parameters. The first convolution reads nearby time samples and the second combines the I and Q rows. Dropout at rate 0.5 regularizes the model. We used the architecture in Table 1 and saved the weights from the epoch with the lowest validation loss.

## 3:15–4:30 | Baseline results

{normalization_choice}{score}

Point to the accuracy-versus-SNR curve. Each point comes from 1,650 held-out frames. Compare the −10 and +18 dB confusion matrices and show what changes along the diagonal. The diagonal gives the fraction correctly classified within each true class. The off-diagonal entries show which classes the model substitutes for one another. Use the high-SNR error as an example of why cleaner observations can still be hard to distinguish.

## 4:30–5:00 | Limitations

These results measure performance on the synthetic RadioML benchmark. Short frames and overlapping class features limit recognition. Real receivers can introduce channel effects and hardware differences that change the I/Q distribution. We would need a separate over-the-air dataset to find out how well the same model transfers.

## Technical Q&A

- **Why split by class and SNR?** It gives each split the same distribution of signal classes and noise conditions.
- **How did you prevent leakage?** We verified disjoint indices, fit scaling on training only, and selected the checkpoint using validation loss.
- **Why does the model receive no SNR value?** The classifier works from I/Q alone. We group predictions by the recorded SNR afterward to measure performance.
- **Why can FFT plots be similar?** Magnitude plots show where the energy lies in frequency and discard phase, which can distinguish modulations with similar bandwidth.
"""
    (REPORTS / "week10_talk_notes.md").write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    build_report()
