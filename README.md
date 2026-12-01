# Automatic Modulation Classification

Week 10 uses RadioML RML2016.10a for data exploration, signal visualization, and a VT-CNN2 baseline.

## VT-CNN2 baseline architecture

`build_model()` in [Notebook 02](02_VT-CNN2_Training.ipynb) follows Table 1 of the project brief. The input is the 2 × 128 I/Q frame, with a channel dimension added for Conv2D: `(2, 128, 1)`.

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

From the project root, create a virtual environment with Python 3.11. The recorded VT-CNN2 run used Python 3.12.3 and TensorFlow 2.22.0 on a GPU.

On Windows with PowerShell, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

The requirements file installs NumPy, pandas, Matplotlib, scikit-learn, TensorFlow, and JupyterLab. Select the Python kernel from that environment when opening either notebook.

### Dataset and full notebook runs

1. Place a trusted copy of RadioML RML2016.10a in `dataset/` or in the project root. Both notebooks recognize `RML2016.10a.tar.bz2`, `RML2016.10a_dict.pkl`, and `RML2016.10a_dict_optimized.pkl`. The dataset is excluded from version control. If you supply the archive, the loader extracts the pickle beside it.
2. Open [Notebook 01](01_Dataset_Exploration_Annotated.ipynb) and run all cells from a fresh kernel to verify the dataset and regenerate the summary tables and signal plots. This replaces the corresponding saved exploration files.
3. Open [Notebook 02](02_VT-CNN2_Training.ipynb) and run all cells from a fresh kernel to preprocess the data, train VT-CNN2, and evaluate it. It loads the dataset independently. Set `DATASET_PATH` in Section 2 to use a specific copy. Each normalization run defaults to a limit of 100 epochs, batches of 1,024, and early stopping after 10 epochs without validation-loss improvement. Set `OUTPUT_DIR` to a new folder to preserve the previous checkpoint, metrics, and plots.

### Saved outputs

Open the saved tables and plots directly to review either notebook's results without loading the dataset. To display the saved VT-CNN2 results interactively, set `OUTPUT_DIR` in Section 2 of Notebook 02 to the saved run, then run Sections 1, 2, and 8 in order.

| Output | Location |
| --- | --- |
| Dataset summary and class/SNR counts | [Summary CSV](results/metrics/dataset_summary.csv) and [distribution CSV](results/metrics/modulation_snr_distribution.csv) |
| Signal visualizations | [Figures folder](results/figures/) with time traces, constellations, and FFT plots |
| VT-CNN2 weights and architecture | [Best checkpoint](results/models/vt_cnn2.weights.h5) and [architecture summary](results/models/vt_cnn2_summary.txt) |
| VT-CNN2 scores and preprocessing artifacts | [Baseline metrics](results/metrics/baseline_metrics.json) and [metrics folder](results/metrics/) |
| VT-CNN2 evaluation plots | [Training curves](results/figures/baseline_training_curves.png), [accuracy versus SNR](results/figures/baseline_accuracy_vs_snr.png), and [confusion matrices](results/figures/baseline_confusion_matrices.png) |

To regenerate the Week 10 report and speaking notes after a run, install ReportLab with `python -m pip install reportlab` and run `python reports/build_week10_report.py` in the same Python environment.

## Reproducing the split and evaluation

Notebook 02 defines and runs the preprocessing pipeline. The dataset is ordered by modulation and SNR before a 70/15/15 stratified split with seed 42. The split has no overlapping indices. I/Q means and standard deviations are fit on training frames and reused for validation and test frames. Validation loss selects the checkpoint. Test predictions are generated from the saved checkpoint at the end of training.

The local archive is 228,491,318 bytes and has SHA-256 `7a1603dd61e557f45b6e113dc0c59be02a14509b77856c31bbb324a993f7974c`. It contains the 640,919,653-byte `RML2016.10a_dict.pkl`. The older expected MD5 referred to the [optimized distribution on Zenodo](https://zenodo.org/records/18397070). The provenance JSON records which local file was used and its measured hash.

Dataset publisher and description: [DeepSig RadioML datasets](https://www.deepsig.ai/datasets/).

An earlier run, made before the architecture was corrected to match Table 1, used a Windows environment with Python 3.14.8, TensorFlow 2.22.0-rc0 on CPU, NumPy 2.5.3, scikit-learn 1.9.1, and Matplotlib 3.11.2. Its results do not apply to the current model.