# Breast Cancer Detection in Ultrasound Images (BUSI)

**Classical image processing vs. deep learning for lesion classification and segmentation**

This project builds two complete pipelines on the BUSI breast ultrasound dataset and compares them under identical conditions (same split, same metrics):

| Pipeline | Classification | Segmentation |
|---|---|---|
| **A: Classical** | Hand-crafted descriptors (intensity, Haar wavelets, GLCM, LBP, edges, Harris, SIFT, shape) + SVM / Random Forest | Otsu, Multi-Otsu, adaptive threshold, region growing, split and merge + morphological clean-up |
| **B: Deep learning** | ResNet50 (raw vs. denoised + CLAHE input) with Grad-CAM explanations | U-Net (raw vs. denoised + CLAHE input) |

Everything lives in a single, reproducible notebook: [`busi_breast_ultrasound_analysis.ipynb`](busi_breast_ultrasound_analysis.ipynb).

---

## Dataset

| Item | Details |
|---|---|
| **Name** | Breast Ultrasound Images Dataset (BUSI) |
| **Source** | <https://www.kaggle.com/datasets/subhajournal/busi-breast-ultrasound-images-dataset> |
| **Licence** | BUSI (Kaggle), Al-Dhabyani et al., Data in Brief, 2020 |
| **Size** | 780 PNG images, about 500 × 615 px on average |
| **Classes** | Normal 133 · Benign 437 · Malignant 210 |
| **Annotations** | Expert lesion masks (several per image in 17 cases; empty for *normal*) |

> Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. *Dataset of breast ultrasound images.* Data in Brief, 28:104863, 2020. DOI: [10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863)

The data is **not** included in this repository. Please download it from the Kaggle page above and check the licence terms there before reuse.

---

## Method at a glance

- **Split:** one stratified 70 / 15 / 15 split (`seed = 42`) shared by every model: 546 train, 117 validation, 117 test images.
- **Model selection** (SVM grid, best epoch, denoising filter) uses train / validation data only. The test set is used for final reporting.
- **Class imbalance:** weighted losses, balanced classifiers, and macro F1 and malignant recall instead of accuracy alone.
- **Multiple masks** per image are merged by union.
- **Leakage audit:** BUSI has no patient IDs, so near-duplicate images across splits are detected with a difference hash.
- **Denoising filter** is chosen quantitatively (PSNR / SSIM on synthetic speckle), not by eye.
- **Explainability:** Grad-CAM on the best validation model, with an error analysis of misclassified cases.

---

## Results

Reported on the held-out test set (117 images for classification, 97 lesion images for segmentation). Single run, seed 42, Tesla T4 GPU.

### Classification

| Model | Accuracy | Macro F1 | Malignant recall |
|---|---:|---:|---:|
| Baseline (always *benign*) | 0.56 | 0.24 | 0.00 |
| SVM, hand-crafted features | 0.778 | 0.714 | 0.774 |
| Random Forest, hand-crafted features | **0.795** | **0.731** | 0.710 |
| ResNet50, raw images | 0.692 | 0.681 | **0.839** |
| ResNet50, denoising + CLAHE | 0.735 | 0.716 | 0.806 |

### Segmentation

| Method | Dice (mean) | Dice (median) | IoU (mean) |
|---|---:|---:|---:|
| **U-Net, raw images** | **0.771** | **0.859** | **0.675** |
| U-Net, denoising + CLAHE | 0.733 | 0.836 | 0.632 |
| Adaptive threshold (best classical) | 0.235 | 0.200 | 0.153 |
| Otsu | 0.187 | 0.136 | 0.118 |
| Multi-Otsu | 0.150 | 0.000 | 0.100 |
| Region growing | 0.136 | 0.000 | 0.092 |
| Split and merge | 0.125 | 0.000 | 0.085 |

### Targets

| Target | Achieved | Met |
|---|---:|:---:|
| Macro F1 ≥ 0.80 | 0.731 | No |
| Malignant recall ≥ 0.85 | 0.710 (best-F1 model) | No |
| Segmentation Dice ≥ 0.70 | 0.771 | Yes |

### How to read these numbers

- **Segmentation is where deep learning clearly wins.** The U-Net more than triples the Dice of the best classical method. Thresholding and region-based methods break down on speckle and acoustic shadows.
- **Classification is much closer.** The Random Forest on hand-crafted features has the best macro F1. Treat this carefully, because of the next point.
- **The ResNet50 runs used random initialisation, not ImageNet weights.** The Kaggle session had no Internet access, so the pretrained download failed and the notebook fell back to training from scratch (the notebook prints a warning and records `pretrained_loaded` in `config.json`). These ResNet figures therefore understate what transfer learning can achieve and should not be read as "deep learning loses to classical features". Re-running with Internet enabled is the first thing to do.
- **Preprocessing is not a clear win.** Denoising + CLAHE raised ResNet macro F1 by 0.035 but lowered U-Net Dice by 0.038. With a single seed and 117 test images, differences of this size are within noise.
- **Normal images are the weak spot** for classical models (SVM recall on *normal* is 0.45), which is expected with only 133 examples.

---

## Limitations

1. **Single centre, single device.** External generalisation is untested.
2. **Possible train / test leakage.** With no patient IDs, the near-duplicate audit found 170 near-identical pairs, 72 of them straddling two splits. Reported scores may be slightly optimistic. A group-aware split is the main methodological improvement to make.
3. **Small test set.** Confidence intervals are wide; no multi-seed evaluation yet.
4. **One annotator.** Inter-observer variability is not measured.
5. **Square resizing** distorts the aspect ratio (deliberate simplification).

**This project is for research and education only and is not a medical device.** A false negative on a cancer case has a high clinical cost; any real use would require clinical validation, regulatory approval and medical supervision.

---

## Getting started

### Option 1: Kaggle (recommended, free GPU)

1. Create a new notebook and upload `busi_breast_ultrasound_analysis.ipynb`.
2. Add the dataset via **Add Data** (search for *BUSI Breast Ultrasound Images Dataset*).
3. Enable **GPU** and **Internet** (Internet is needed to download the ImageNet weights).
4. Run all cells. The dataset root is detected automatically.

### Option 2: Local machine

```bash
git clone <your-repo-url>
cd busi-breast-ultrasound

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Download the dataset from Kaggle and extract it so that this folder exists:
#   data/Dataset_BUSI_with_GT/{normal,benign,malignant}
# or point to it explicitly:
export BUSI_ROOT=/path/to/Dataset_BUSI_with_GT

jupyter notebook busi_breast_ultrasound_analysis.ipynb
```

Useful switches (environment variables):

| Variable | Effect |
|---|---|
| `BUSI_ROOT` | Path to the folder containing `normal/`, `benign/`, `malignant/` |
| `FAST_DEBUG=1` | Tiny run (small ResNet18, 1 epoch, small images) to smoke-test the notebook in minutes |

In the notebook, set `REQUIRE_PRETRAINED = True` to make the run fail instead of silently falling back to random weights.

### Outputs

Everything is written to `./outputs/` (or `/kaggle/working/` on Kaggle):

```
outputs/
├── figures/                      # every figure used in the analysis (PNG)
├── split.csv                     # the shared train / val / test split
├── features.csv                  # 43 hand-crafted features per image
├── results_classification.csv
├── results_segmentation.csv
├── environment.csv               # library versions and hardware
├── config.json                   # seeds, sizes, epochs, pretrained_loaded flag
└── resnet_*.pt, unet_*.pt        # trained weights
```

---

## Repository structure

```
.
├── busi_breast_ultrasound_analysis.ipynb
├── requirements.txt
└── README.md
```

## References

- Al-Dhabyani et al., *Dataset of breast ultrasound images*, Data in Brief, 2020.
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017.
- Harris & Stephens, 1988 · Lowe (SIFT), IJCV 2004 · Otsu, 1979 · Zuiderveld (CLAHE), 1994.
