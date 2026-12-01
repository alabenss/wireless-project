# Week 10 five-minute presentation

## 0:00–0:40 | Question and dataset

We ask how reliably a CNN can identify modulation from 128 complex I/Q samples and how accuracy changes with SNR. The receiver observes a short signal frame and must infer which modulation was used. RadioML RML2016.10a provides 220,000 frames across 11 classes and 20 SNR levels, from −20 to +18 dB. Every class and SNR combination contains 1,000 frames. That balance makes it possible to compare noise conditions without a change in class proportions.

## 0:40–1:35 | Signal evidence

Start with the QPSK time traces. I and Q are two coordinates for the same complex sample. Their relative changes carry amplitude and phase information. At −10 dB, noise weakens the visible pattern. With higher SNR, the signal's structure becomes easier to see. Move to one row of the constellation figure and point out that raw points include transitions between symbols. Then compare the BPSK and QPSK FFT magnitudes. Their envelopes can look similar because the magnitude spectrum discards phase. Each panel is normalized to its own peak so the comparison is about shape.

## 1:35–2:30 | Leakage control

We stratify on the class and the SNR together. Each group gives 700 training, 150 validation and 150 test frames. We verify that the indices do not overlap and save them with seed 42 so the same frames can be found again. We fit separate I and Q means and standard deviations using only training data. Applying those fixed values to validation and test makes the inputs comparable. Validation loss selects the checkpoint, and the test split measures its performance. Each test prediction is made from I/Q alone and grouped by SNR afterward.

## 2:30–3:15 | Reference model

VT-CNN2 uses two unpadded convolutions, a 128-unit dense layer and an 11-class softmax. It has 1,395,291 trainable parameters. The first convolution reads nearby time samples and the second combines the I and Q rows. Dropout at rate 0.5 regularizes the model. We used the architecture in Table 1 and saved the weights from the epoch with the lowest validation loss.

## 3:15–4:30 | Baseline results

We compared channel-wise standardization and per-frame L2 on the validation set. Standardization reached a validation loss of 1.25 or lower in 12 epochs, compared with 22 for L2. L2 improved validation macro-F1 by 0.29 percentage points in this run, so we kept the faster-training standardization method as our baseline.

We selected the standardized checkpoint at epoch 24 by validation loss. On the separate test set of 33,000 frames, it achieved 53.15% accuracy and 54.28% macro-F1. Accuracy was 18.12% at −10 dB and 78.61% at +18 dB. At +18 dB, the largest error was QAM16 predicted as QAM64, which occurred in 103 out of 150 cases for that true class.

Point to the accuracy-versus-SNR curve. Each point comes from 1,650 held-out frames. Compare the −10 and +18 dB confusion matrices and show what changes along the diagonal. The diagonal gives the fraction correctly classified within each true class. The off-diagonal entries show which classes the model substitutes for one another. Use the high-SNR error as an example of why cleaner observations can still be hard to distinguish.

## 4:30–5:00 | Limitations

These results measure performance on the synthetic RadioML benchmark. Short frames and overlapping class features limit recognition. Real receivers can introduce channel effects and hardware differences that change the I/Q distribution. We would need a separate over-the-air dataset to find out how well the same model transfers.

## Technical Q&A

- **Why split by class and SNR?** It gives each split the same distribution of signal classes and noise conditions.
- **How did you prevent leakage?** We verified disjoint indices, fit scaling on training only, and selected the checkpoint using validation loss.
- **Why does the model receive no SNR value?** The classifier works from I/Q alone. We group predictions by the recorded SNR afterward to measure performance.
- **Why can FFT plots be similar?** Magnitude plots show where the energy lies in frequency and discard phase, which can distinguish modulations with similar bandwidth.
