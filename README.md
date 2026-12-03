# Smart Spraying: Corn Pest Classification with a Frozen Xception

Vision module of a targeted-spraying prototype: a camera on a Raspberry Pi photographs the plant, a CNN recognizes the pest among **6 corn pest classes**, and a relay triggers the pump only when a pest is detected.

This repository rebuilds the classifier with a **frozen ImageNet-pretrained Xception** and a **clean evaluation**, and documents why the score of the original group project was optimistic.

## Data

[mathewGlenn/Corn-Pest-Dataset](https://github.com/mathewGlenn/Corn-Pest-Dataset) (Apache 2.0), images derived from IP102. 6 classes (Army Worm, Corn Aphid, Corn Borer, Flea Beetle, White Grub, Wire Worm), **6,984 images**. The author's `Train` folder is **already augmented**. Not included here: clone it into `data/` (or set `CORN_PEST_DIR`).

```bash
git clone --depth 1 https://github.com/mathewGlenn/Corn-Pest-Dataset.git data/Corn-Pest-Dataset
```

## Why a rebuild

The original pipeline merged the author's augmented `Train` folder with `Valid` and `Test`, then re-split at random. Augmented variants of the same photo can then land in both training and test sets.
A simple perceptual hash (16×16 grayscale, ≤ 20-bit Hamming distance) finds a near-duplicate in `Train` for **5–7.5% of `Valid` images**. This is a **lower bound**: rotated or cropped copies are not detected.

## Model

- **Backbone:** Xception pretrained on ImageNet, `include_top=False`, **frozen**, with Xception's own `preprocess_input` (pixels in [−1, 1]).
- **Head:** Global Average Pooling → Dropout(0.5) → 3 × Dense(1024, ReLU) → Dense(6, softmax).
- **Training:** Adam (1e-4), sparse categorical cross-entropy, early stopping on validation loss (patience 5, best weights restored).
- Because the backbone is frozen, the 2,048-dimensional features are computed once and the head is trained on them; this is mathematically the same model and much faster (checked in the notebook).
- **Split:** the author's `Train` folder for training; the original `Valid` folder cut into validation (580 images) and test (604 images), never seen during training or model selection.

## Results

| Measure | Result |
|---|---|
| **Test accuracy, clean split (604 images)** | **85.6%**, 95% Wilson CI [82.6%, 88.2%] (16 epochs) |
| Mean over 5 seeds | 85.0% ± 1.1 (test), 83.9% ± 0.9 (validation) |
| Same frozen model with the original merge-and-resplit protocol | 93.3% ± 1.2 on its 140-image test, 90.9% ± 0.6 on its validation |
| Weakest class | Corn Borer, recall 71% (18 of 94 predicted as Army Worm, another caterpillar) |
| Strongest classes | Flea Beetle 93%, White Grub 92%, Corn Aphid 91% recall |
| Train vs validation accuracy at the end | ~94% vs ~86% |

**How to read the gap:** the original protocol scores 6 to 8 points higher. That gap mixes two causes that are **not separated** here: leakage of augmented copies, and different train/test sets.

**Deployment (original prototype, not this rebuild):** about **80% accuracy in real-camera trials** on the Raspberry Pi, a domain gap between clean web images (centered, well-lit insects) and field conditions (leaves, shadows, blur, partial insects).

## Next steps (not done)

- Fine-tune the last Xception blocks with a low learning rate, on the same clean split.
- On-the-fly augmentation (photometric and geometric), more Corn Borer / Army Worm examples.
- Add images taken with the real camera to reduce the domain gap.
- Quantize to int8 (TFLite) for the Raspberry Pi.

## Repository structure

| Path | Content |
|---|---|
| `notebooks/01_donnees.ipynb` | Dataset structure, original split, near-duplicate detection |
| `notebooks/02_xception_gele.ipynb` | Frozen Xception + head, clean test with CI, confusion matrix, errors, protocol comparison over 5 seeds |
| `results/` | Test result, per-protocol results, confusion matrix |

Notebooks are written in French. `02_xception_gele.ipynb` runs on CPU in a few minutes, or on Colab / Kaggle (the dataset is cloned automatically there).

## Getting started

Requirements: Python 3.11 (TensorFlow 2.16 or later; see `requirements.txt`). The dataset must be cloned into `data/` first (see [Data](#data)).

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```
