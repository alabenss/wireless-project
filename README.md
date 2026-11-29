# Automatic Modulation Classification

Week 10 uses RadioML RML2016.10a for data exploration, signal visualization, and a VT-CNN2 baseline.

## VT-CNN2 baseline architecture

`build_model()` in `baseline.py` follows Table 1 of the project brief. The input is the 2 × 128 I/Q frame, with a channel dimension added for Conv2D: `(2, 128, 1)`.

| Layer | Details | Activation / regularization | Output shape | Parameters |
| --- | --- | --- | --- | ---: |
| Input | I/Q frame | | (2, 128, 1) | 0 |
| Conv2D | 256 filters, kernel 1 × 3 | ReLU | (2, 126, 256) | 1,024 |
| Dropout | | rate 0.5 | (2, 126, 256) | 0 |
| Conv2D | 80 filters, kernel 2 × 3 | ReLU | (1, 124, 80) | 122,960 |
| Dropout | | rate 0.5 | (1, 124, 80) | 0 |
| Flatten | | | (9920) | 0 |
| Dense | 128 units | ReLU | (128) | 1,269,888 |
| Dropout | | rate 0.5 | (128) | 0 |
| Dense (output) | 11 units | Softmax | (11) | 1,419 |

Total trainable parameters: 1,395,291.

**No padding.** Table 1 does not specify any padding, so the model has no zero-padding layers and both convolutions use the Keras default, `padding="valid"`. The model also has no pooling layers.

**Settings not specified in Table 1.** These are our choices: Glorot uniform initialization for the convolutions and the output layer, He normal initialization for the 128-unit dense layer, the Adam optimizer with a learning rate of 0.001, sparse categorical cross-entropy loss, and a batch size of 1,024.

## Run locally

1. Open a terminal in this directory. Use Python 3.11 for a new environment and install the dependencies with `python -m pip install -r requirements.txt`. Select that environment as the notebook kernel. The baseline also runs from the terminal without Jupyter.
2. Put the trusted RadioML archive or pickle in `dataset/` or alongside the notebook. The loader recognizes `RML2016.10a.tar.bz2`, `RML2016.10a_dict.pkl`, and `RML2016.10a_dict_optimized.pkl`. To reproduce a run from a specific copy, pass its path explicitly. The dataset is excluded from version control.
3. Run `01_Dataset_Exploration_Annotated (2).ipynb` from top to bottom for exploration and figures. Then run `02_VT-CNN2_Training.ipynb` from top to bottom for preprocessing, splitting, training, and results. Step 4 is the terminal alternative for training.
4. Train from the terminal:

   ```powershell
   python baseline.py --dataset dataset/RML2016.10a_dict.pkl
   ```

   The default limit is 50 epochs with early stopping after 10 epochs without validation-loss improvement. Use `--epochs` to set a shorter run, and use `--output-dir` to keep multiple experiments separate. The default batch size is 1,024, which is our own choice. CPU-only training can take substantially longer than GPU training.

5. Open `results/models/` for the best validation-loss weights and architecture summary, `results/metrics/` for provenance, split artifacts, training history, and evaluation tables, and `results/figures/` for the signal plots and baseline results.

To regenerate the Week 10 report and speaking notes after a run, install ReportLab with `python -m pip install reportlab` and run `python reports/build_week10_report.py`.

## Reproducing the split and evaluation

Both entry points use `radioml.py`. The dataset is ordered by modulation and SNR before a 70/15/15 stratified split with seed 42. The split has no overlapping indices. I/Q means and standard deviations are fit on training frames and reused for validation and test frames. Validation loss selects the checkpoint. Test predictions are generated from the saved checkpoint at the end of training.

The local archive is 228,491,318 bytes and has SHA-256 `7a1603dd61e557f45b6e113dc0c59be02a14509b77856c31bbb324a993f7974c`. It contains the 640,919,653-byte `RML2016.10a_dict.pkl`. The older expected MD5 referred to the [optimized distribution on Zenodo](https://zenodo.org/records/18397070). The provenance JSON records which local file was used and its measured hash.

Dataset publisher and description: [DeepSig RadioML datasets](https://www.deepsig.ai/datasets/).

An earlier run, made before the architecture was corrected to match Table 1, used a Windows environment with Python 3.14.8, TensorFlow 2.22.0-rc0 on CPU, NumPy 2.5.3, scikit-learn 1.9.1, and Matplotlib 3.11.2. Its results do not apply to the current model.