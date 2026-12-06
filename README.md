# PUSL3123 - Artificial Intelligence & Machine Learning Coursework
# Group 117

BSc (Hons) Data Science - NSBM Green University (in partnership with the University of Plymouth)

## Team Members
- **Isiwara Didulani Kumarage** (`@IsiwaraKumarage8`) — Exercises 1 & 2 (MLP Baseline & Convolutional Neural Networks)
- **Sithuli Somachandra** (`@Sithuli313`) — Exercises 3 & 4 (Regularisation & Architecture Complexity Analysis)

## Repository Structure

PUSL3123-AI-ML-Coursework/
├── Assessment_1/
│   ├── figures/
│   │   ├── exercise_1_mlp_loss.png
│   │   ├── exercise_2_cnn_vs_mlp.png
│   │   ├── exercise_3_regularisation.png
│   │   ├── exercise_4_complexity.png
│   │   ├── exercise_4_trainloss.png
│   │   └── exercise_4_width_depth.png
│   └── notebooks/
│       ├── Exercise_1.ipynb
│       ├── Exercise_2.ipynb
│       ├── Exercise_3.ipynb
│       └── Exercise_4.ipynb
└── README.md


## How We Ran the Experiments

To keep the comparisons fair across all models in **Assessment 1**, we used the exact same dataset split and training settings for every notebook:

* **Dataset:** CIFAR-10 (`32×32` RGB images, 10 classes)
* **Split:** 45,000 train / 5,000 validation / 10,000 test (`seed = 42`)
* **Optimizer & Loss:** Adam (`lr = 0.001`), Cross-Entropy Loss
* **Training:** 20 epochs, batch size `64`
* **Tools:** Python, PyTorch, Torchvision, Matplotlib, NumPy

## Assessment 1: What We Did & Key Results

### 1. Exercise 1 — MLP Baseline (`notebooks/Exercise_1.ipynb`)

* **Done by:** Isiwara Kumarage
* **What it does:** Flattens each `3×32×32` image into a `3,072`-element vector and passes it through fully connected layers (`3072 → 512 → 256 → 10`, `1,707,274` parameters).
* **What happened:** The model started overfitting quickly after Epoch 6. Training loss dropped down to `0.5184` (`81.53%` train accuracy), while validation loss hit its lowest point of `1.4108` at Epoch 6 and climbed to `2.2283` by Epoch 20 (`51.06%` test accuracy). Flattening the image loses 2D spatial structure, so the MLP ends up memorising pixel patterns instead of generalising.

---

### 2. Exercise 2 — Baseline CNN (`notebooks/Exercise_2.ipynb`)

* **Done by:** Isiwara Kumarage
* **What it does:** Uses three stacked `Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d` blocks with `Dropout(0.3)` (`60,362` parameters — **96.46% fewer** than the MLP) to capture local image features.
* **What happened:** Performed significantly better than the MLP across all 20 epochs. Best validation loss dropped to `0.8562` at Epoch 5 (compared to `1.4108` for the MLP) and test accuracy jumped from **`51.06%`** to **`69.74%`** (`+18.68` percentage points).

---

### 3. Exercise 3 — Regularisation Techniques (`notebooks/Exercise_3.ipynb`)

* **Done by:** Sithuli Somachandra
* **What it does:** Evaluates regularisation strategies—including Dropout, L2 weight decay and data augmentation—to control overfitting and narrow the train–validation generalisation gap on CIFAR-10.
* **What happened:** Adding regularisation penalised co-adaptation of feature maps and increased effective training diversity, slowing training memorisation while improving validation stability across later epochs.

---

### 4. Exercise 4 — Testing Model Width vs. Depth (`notebooks/Exercise_4.ipynb`)

* **Done by:** Sithuli Somachandra
* **What it does:** Tested 6 unregularised CNN variants (`FlexibleCNN`) by changing the number of channels (`W1`, `W2`, `W3`) and the number of convolutional blocks (`D1`, `D2`, `D3`):

| Model | Channels & Depth | Parameters | Test Accuracy | Overfitting Gap (`Train% - Test%`) |
| --- | --- | --- | --- | --- |
| **W1** | `(16, 32)`, depth 2 | 16,490 | 64.96% | 4.86% |
| **W2** | `(32, 64)`, depth 2 | 60,362 | 69.12% | 10.67% |
| **W3** | `(64, 128)`, depth 2 | 228,810 | 70.79% | 22.84% |
| **D1** | `(32, 64)`, depth 2 | 60,362 | 69.00% | 10.75% |
| **D2** | `(32, 64, 128)`, depth 3 | 113,738 | **73.62%** | 21.30% |
| **D3** | `(32, 64, 128, 256)`, depth 4 | 396,874 | **75.04%** | 22.74% |

* **What happened:** Adding more layers (depth) worked better and used fewer parameters than making shallow layers wider. Going from 2 to 3 blocks (`D2`, `113.7k` params) reached **73.62%** test accuracy—beating the much wider 2-block `W3` model (`228.8k` params, **70.79%**) with roughly half the parameters. Larger unregularised models (`W3`, `D2`, `D3`) also overfit more (`>21%` train–test gap).

## Main Takeaways

1. **CNNs beat MLPs on images:** Preserving 2D spatial structure lowered best validation loss from `1.4108` (Exercise 1) to `0.8562` (Exercise 2) and boosted test accuracy by `+18.68` percentage points.
2. **Depth beats width:** Deeper CNNs (`D2`, `D3`) reached higher accuracy (`73.62%`–`75.04%`) with fewer parameters than widening a 2-block network (`W3`, `70.79%`).
3. **Bigger models need regularisation:** Without regularisation in Exercise 4, scaling capacity pushed the train–test gap past `20%`, confirming why Dropout, BatchNorm and data augmentation are essential for generalisation.

## Running the Code

git clone https://github.com/IsiwaraKumarage8/PUSL3123-AI-ML-Coursework.git
cd PUSL3123-AI-ML-Coursework
pip install torch torchvision matplotlib numpy
