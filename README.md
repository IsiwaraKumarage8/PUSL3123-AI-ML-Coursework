# PUSL3123-AI-ML-Coursework
# Group 117

Repository for **PUSL3123 (Artificial Intelligence & Machine Learning)** coursework at NSBM Green University (in partnership with the University of Plymouth).

## Contributors
- **Isiwara Kumarage** (`@IsiwaraKumarage8`) — Exercises 1 & 2 (MLP Baseline & Baseline CNN)
- **Sithuli Somachandra** — Exercise 4 (Effect of Model Width & Depth)

## Repository Structure
```text
PUSL3123-AI-ML-Coursework/
├── Assessment_1/
│   ├── figures/
│   │   ├── exercise_1_mlp_loss.png
│   │   └── exercise_2_cnn_vs_mlp.png
│   ├── notebooks/
│   │   ├── Exercise_1.ipynb
│   │   └── Exercise_2.ipynb
│   └── README.md
└── README.md

```

```

---

## How We Ran the Experiments
To keep the comparisons fair across all models in **Assessment 1**, we used the exact same dataset split and training settings for every notebook:
- **Dataset:** CIFAR-10 (`32×32` RGB images, 10 classes)
- **Split:** 45,000 train / 5,000 validation / 10,000 test (`seed = 42`)
- **Optimizer & Loss:** Adam (`lr = 0.001`), Cross-Entropy Loss
- **Training:** 20 epochs, batch size `64`
- **Tools:** Python, PyTorch, Torchvision, Matplotlib, NumPy

---

## Assessment 1: What We Did & Key Results

### 1. Exercise 1 — MLP Baseline (`notebooks/Exercise_1.ipynb`)
- **Done by:** Isiwara Kumarage
- **What it does:** Flattens each `3×32×32` image into a `3,072`-element vector and passes it through fully connected layers.
- **What happened:** The model started overfitting quickly after Epoch 6. Training loss kept dropping down to `~0.52`, while validation loss hit its lowest point of `~1.41` at Epoch 6 and then climbed all the way up to `~2.22` by Epoch 20. Flattening the image loses spatial structure, so the MLP ends up memorizing pixel patterns instead of generalizing.

![Exercise 1 MLP Loss](Assessment_1/figures/exercise_1_mlp_loss.png)

---

### 2. Exercise 2 — Baseline CNN (`notebooks/Exercise_2.ipynb`)
- **Done by:** Isiwara Kumarage
- **What it does:** Uses stacked `Conv2d` + `ReLU` + `MaxPool2d` blocks to capture local image features with far fewer parameters than the dense MLP.
- **What happened:** Performed much better than the MLP across all 20 epochs. Validation loss dropped to `~0.87` around Epochs 5–6 (compared to `~1.41` for the MLP), showing how much difference convolutional layers make on image classification.

![Exercise 2 CNN vs MLP Loss](Assessment_1/figures/exercise_2_cnn_vs_mlp.png)

---

### 3. Exercise 4 — Testing Model Width vs. Depth
- **Done by:** Sithuli Somachandra
- **What it does:** Tested 6 CNN variants (`FlexibleCNN`) by changing the number of channels (`W1`, `W2`, `W3`) and the number of convolutional blocks (`D1`, `D2`, `D3`):

| Model | Channels & Depth | Parameters | Test Accuracy | Overfitting Gap (`Train% - Test%`) |
| :--- | :--- | :---: | :---: | :---: |
| **W1** | `(16, 32)`, depth 2 | 16,490 | 64.96% | 4.86% |
| **W2** | `(32, 64)`, depth 2 | 60,362 | 69.12% | 10.67% |
| **W3** | `(64, 128)`, depth 2 | 228,810 | 70.79% | 22.84% |
| **D1** | `(32, 64)`, depth 2 | 60,362 | 69.00% | 10.75% |
| **D2** | `(32, 64, 128)`, depth 3 | 113,738 | **73.62%** | 21.30% |
| **D3** | `(32, 64, 128, 256)`, depth 4 | 396,874 | **75.04%** | 22.74% |

- **What happened:** Adding more layers (depth) worked better and used fewer parameters than making shallow layers wider. Going from 2 to 3 blocks (`D2`, `113.7k` params) reached **73.62%** test accuracy—beating the much wider 2-block `W3` model (`228.8k` params, **70.79%**) with roughly half the parameters. Larger models (`W3`, `D2`, `D3`) also overfit more (`>21%` train–test gap) since we didn't apply regularization yet.

---

## Main Takeaways
1. **CNNs beat MLPs on images:** Preserving 2D spatial structure lowered best validation loss from `~1.41` (Exercise 1) to `~0.87` (Exercise 2).
2. **Depth beats width:** Deeper CNNs (`D2`, `D3`) reached higher accuracy with fewer parameters than widening a 2-block network (`W3`).
3. **Bigger models need regularization:** Once training accuracy passes `95%`, the train–test gap widens past `20%`, pointing to the need for Dropout, BatchNorm, or data augmentation.

---

## Running the Code
```bash
git clone https://github.com/IsiwaraKumarage8/PUSL3123-AI-ML-Coursework.git
cd PUSL3123-AI-ML-Coursework
pip install torch torchvision matplotlib numpy
```
