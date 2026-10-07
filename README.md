# Aesthetics Optimizer

Click on the image to watch the live demo!

[![Watch the video](https://miro.medium.com/v2/resize:fit:4800/format:webp/1*xvERlzbHFaHzmXylsR-lrA.png)](https://vimeo.com/1186589109?share=copy&fl=sv&fe=ci)

Personalised fMRI prediction from aesthetic image history.

Given a user's ranked history of images, this system predicts the whole-brain fMRI response to a new, unseen image. The architecture uses cross-attention over calibration sets of image–fMRI pairs. It encodes visual semantics and low-level perceptual structure to predict activation across 1,024 DiFuMo brain parcels (Yeo-7 network breakdown included). It then uses non-gradient-based optimisation approaches to optimise the aesthetics of a generative flow field. The app offers four optimisers (CMA-ES, Bayesian optimisation with Optuna, random search and a diffusion-model sampler), and the score they maximise is a weighted sum of the predicted Limbic (50%), DMN (35%) and Visual (15%) network activation.

The model was trained on the [BOLD5000](https://bold5000-dataset.github.io/website/) dataset via the [WAVE-BOLD5000](https://huggingface.co/datasets/PPWangyc/WAVE-BOLD5000) preprocessed release. The project is written up, including what failed, in the accompanying [Medium article](https://suzume1.medium.com/i-tried-to-build-an-aesthetic-model-of-the-human-brain-i-failed-heres-what-i-learned-13c75644258a).

---

## Repository structure

```
AestheticsOptimizer/
│
├── main.py                           # PyQt6 application entry point, including the optimiser backends
├── inference.py                      # Model inference pipeline (MobileCLIP2-S0, MobileNetV3-Small, predictor)
├── calibration.py                    # Image upload and drag-to-rank calibration panel
├── brain_viz.py                      # Yeo-7 network activation panel (animated)
├── flowfield.py                      # Generative flow-field renderer
├── log_panel.py                      # Thread-safe real-time log panel
│
├── notebook_a_preprocessing.ipynb    # Feature extraction: MobileCLIP2-S0 + MobileNetV3-Small, BOLD preprocessing
├── notebook_b_training.ipynb         # Model training, evaluation, Yeo-7 breakdown
├── training_history.json             # Loss, learning rate and Pearson r from the Notebook B run
├── training_summary.png              # Plots of the same run (loss, learning rate, per-subject r)
│
├── requirements.txt
├── LICENSE
│
├── model/
│   └── best_model.tar.xz             # Compressed model checkpoint (incomplete, see Model)
└── diffusion_model/
    └── best_denoiser.pt              # Denoiser checkpoint for the Diffusion Model optimiser
```

---

## Model

**The checkpoint archive in this repository is incomplete.** `model/best_model.tar.xz` is 3,809,280 bytes and cuts off part-way: `xz -t` fails with "Unexpected end of input" and `tar` reports a truncated archive. The archive header lists `best_model.pt` at about 78.4 MB, but the archive ends before the file is complete. Decompressing it will not give a usable `best_model.pt`.

Until a complete copy is uploaded, regenerate the checkpoint by running Notebook A and then Notebook B (see [Notebooks](#notebooks)). Notebook B saves `best_model.pt`, `training_history.json` and `training_summary.png` to its `output_dir` (`/kaggle/working/model`). Copy `best_model.pt` into `model/`, or point the app at it with the `BOLD_CKPT` environment variable.

A complete archive would be decompressed with:

```bash
cd model/
tar -xJvf best_model.tar.xz
```

This produces `best_model.pt`, which contains the model state dict and the training config (`CFG`).

**Architecture:** `CalibratedBoldPredictor` applies cross-attention over calibration tokens (image features and Fourier-encoded aesthetic rank scores). The result feeds into a 4-layer MLP that predicts 1,024-dimensional whole-brain BOLD activation.

**Training results:**

| Subject  | Mean Pearson r (1,024 parcels) |
|----------|--------------------------------|
| CSI1     | 0.1243                         |
| CSI2     | 0.0347                         |
| CSI3     | 0.0812                         |
| CSI4     | 0.0694                         |
| **Mean** | **0.0774**                     |

These are from `training_history.json`. Each subject is tested on held-out images (30 for CSI1 to CSI3, 28 for CSI4), using 30 calibration images from that subject's training split and averaging over 10 repetitions.

Visual network predictions were strongest for every subject (r ≈ 0.14–0.28). The Limbic network, which carries the largest weight (50%) in the app's aesthetic score, was weak and inconsistent: r was 0.101 for CSI1 and 0.076 for CSI3, and close to zero for CSI2 (-0.003) and CSI4 (-0.007). The model did not reliably recover Limbic signal. The per-network figures come from Notebook B's Yeo-7 output, which uses a single random calibration set and 26 Limbic parcels, and the notebook does not test significance.

---

## Notebooks

Run the notebooks on Kaggle with a GPU. The recorded Notebook B run used two Tesla T4 GPUs and took about 529 minutes for 25 epochs.

- **Notebook A** (`notebook_a_preprocessing.ipynb`) handles data download from HuggingFace, feature extraction (MobileCLIP2-S0 and MobileNetV3-Small multi-layer hooks), the Yeo-7 to DiFuMo-1024 parcel mapping, and BOLD preprocessing. Its output folder (`/kaggle/working/preprocessed`) holds the per-subject `.npz` files, `test_image_names.json` and `yeo7_difumo1024_assignment.npy`.
- **Notebook B** (`notebook_b_training.ipynb`) handles training, evaluation, and Yeo-7 network breakdown. It reads Notebook A's output from `preprocessed_dir` in its config cell, which currently points to the author's own Kaggle dataset. Change it to wherever your Notebook A output is.

Set a HuggingFace token as a Kaggle secret named `HF_TOKEN`. Notebook A uses it to log in before downloading WAVE-BOLD5000, and carries on without a token if the secret is missing.

The diffusion denoiser in `diffusion_model/best_denoiser.pt` was trained in a "Notebook C", which `main.py` and `inference.py` refer to but which is not included in this repository.

---

## Desktop application

The PyQt6 app (`main.py`) runs inference interactively and shows:

- live Yeo-7 network activation bars,
- an animated aesthetic score,
- a sparkline of score history, and
- generative art that evolves towards higher aesthetics.

**Optimisers:** a dropdown in the app chooses between CMA-ES, Bayesian (Optuna), Random Search and Diffusion Model. The Diffusion Model option samples candidate parameters from `diffusion_model/best_denoiser.pt` and falls back to Random Search if that file is missing. Each candidate is scored through the full render, encode and BOLD-prediction pipeline, so the scores are comparable across optimisers.

**Dependencies:**

```bash
pip install -r requirements.txt
pip install torchvision
```

`requirements.txt` lists PyQt6, numpy, torch, open-clip-torch, cma, Pillow and scipy. It does not list `torchvision`, which `inference.py` needs, so install it separately. On first run `main.py` installs `cma` and `optuna` itself if they are missing. It also downloads the MobileCLIP2-S0 weights from HuggingFace (about 300 MB, per the app's own message) before the window opens.

**Files the app needs:**

- `model/best_model.pt`, which you must regenerate (see [Model](#model)). Set `BOLD_CKPT` to use another path.
- `preprocessed/yeo7_difumo1024_assignment.npy`, which is produced by Notebook A and is not included in this repository. Set `YEO_PATH` to use another path.
- `diffusion_model/best_denoiser.pt`, which is included. Set `DIFFUSION_CKPT` to use another path.

If either of the first two is missing, `ModelHub` raises a `FileNotFoundError` that names the missing path.

**Run** (from the repository root):

```bash
python main.py
```

Confirm from the UI logs that all models have loaded.

---

## Dataset

- [BOLD5000](https://bold5000-dataset.github.io/website/) — Chang et al., 2019. fMRI while four subjects viewed 5,000 real-world images.
- [WAVE-BOLD5000](https://huggingface.co/datasets/PPWangyc/WAVE-BOLD5000) — Wang et al., 2026. A whole-brain preprocessed version with DiFuMo-1024 parcellation.
