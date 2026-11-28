# Automatic Modulation Classification

Week 10 uses RadioML RML2016.10a for data exploration, signal visualization, and a VT-CNN2 baseline.

## Run locally

1. Open a terminal in this directory. Use Python 3.11 for a new environment and install the dependencies with `python -m pip install -r requirements.txt`. Select that environment as the notebook kernel. The baseline also runs from the terminal without Jupyter.
2. Put the trusted RadioML archive or pickle in `dataset/` or alongside the notebook. The loader recognizes `RML2016.10a.tar.bz2`, `RML2016.10a_dict.pkl`, and `RML2016.10a_dict_optimized.pkl`. To reproduce a run from a specific copy, pass its path explicitly. The dataset is excluded from version control.
3. Run `01_Dataset_Exploration_Annotated (2).ipynb` from top to bottom for exploration, figures, and preprocessing. Its final cell displays the model and explains how to launch training.
4. Train from the terminal:

   ```powershell
   python baseline.py --dataset dataset/RML2016.10a_dict.pkl
   ```

   The default limit is 50 epochs with early stopping after 10 epochs without validation-loss improvement. Use `--epochs` to set a shorter run, and use `--output-dir` to keep multiple experiments separate. The default batch size is 1,024, as specified in Table 1 of the brief. CPU-only training can take substantially longer than GPU training.

5. Open `results/models/` for the best validation-loss weights and architecture summary, `results/metrics/` for provenance, split artifacts, training history, and evaluation tables, and `results/figures/` for the signal plots and baseline results.

To regenerate the Week 10 report and speaking notes after a run, install ReportLab with `python -m pip install reportlab` and run `python reports/build_week10_report.py`.

## Reproducing the split and evaluation

Both entry points use `radioml.py`. The dataset is ordered by modulation and SNR before a 70/15/15 stratified split with seed 42. The split has no overlapping indices. I/Q means and standard deviations are fit on training frames and reused for validation and test frames. Validation loss selects the checkpoint. Test predictions are generated from the saved checkpoint at the end of training.

The local archive is 228,491,318 bytes and has SHA-256 `7a1603dd61e557f45b6e113dc0c59be02a14509b77856c31bbb324a993f7974c`. It contains the 640,919,653-byte `RML2016.10a_dict.pkl`. The older expected MD5 referred to the [optimized distribution on Zenodo](https://zenodo.org/records/18397070). The provenance JSON records which local file was used and its measured hash.

Dataset publisher and description: [DeepSig RadioML datasets](https://www.deepsig.ai/datasets/).

The local run used the existing Windows environment with Python 3.14.8, TensorFlow 2.22.0-rc0 on CPU, NumPy 2.5.3, scikit-learn 1.9.1, and Matplotlib 3.11.2.
