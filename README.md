# PUSL3123 – Artificial Intelligence & Machine Learning Coursework

Group submission for **PUSL3123 (Artificial Intelligence & Machine Learning)**, University of Plymouth. It covers neural network fundamentals, convolutional architectures, regularisation and model capacity trade offs on CIFAR-10, implemented in Python and PyTorch.

## Contributors and Task Allocation

| Team member | GitHub | Exercises | Focus |
|---|---|---|---|
| **Kumarage Isiwara Didulani** | [@IsiwaraKumarage8](https://github.com/IsiwaraKumarage8) | 1 and 2 | MLP baseline on CIFAR-10; CNN vs MLP comparison |
| **Sithuli Somachandra** | [@Sithuli313](https://github.com/Sithuli313) | 3 and 4 | Dropout and data augmentation; effect of width and depth |

## Repository Structure

```
PUSL3123-AI-ML-Coursework/
├── Assessment_1/
│   ├── figures/
│   │   ├── exercise_1_mlp_loss.png
│   │   ├── exercise_2_cnn_vs_mlp.png
│   │   ├── exercise_3_losses.png
│   │   ├── exercise_4_width_depth.png
│   │   ├── exercise_4_complexity.png
│   │   └── exercise_4_trainloss.png
│   └── notebooks/
│       ├── Exercise_1.ipynb
│       ├── Exercise_2.ipynb
│       ├── exercise_3.ipynb
│       └── exercise_4.ipynb
└── README.md
```

## Dataset and Experimental Setup

CIFAR-10 contains 60,000 colour images (32 × 32 pixels) in 10 classes.

| Setting | Value |
|---|---|
| Data split | 45,000 train / 5,000 validation / 10,000 test |
| Preprocessing | Per-channel normalisation |
| Batch size | 64 |
| Optimiser | Adam, learning rate 0.001 |
| Loss function | Cross-entropy |
| Epochs | 20 |
| Random seed | 42 |

The test set is never used for training or model selection. All results are single-seed, final-epoch values.

## Exercises and Key Findings

### Exercise 1: Multi-Layer Perceptron

A three-layer MLP (3,072 → 512 → 256 → 10) is the reference point.

| Parameters | Train acc. | Validation acc. | Test acc. | Train–test gap |
|---|---|---|---|---|
| 1,707,274 | 83.55% | 51.12% | 51.06% | 32.49 pts |

The model overfits heavily. Validation loss is lowest at epoch 6 (1.4108) and then rises to 2.2283. Flattening the image removes its spatial structure.

### Exercise 2: Convolutional Neural Network

A CNN (conv32 → pool → conv64 → pool → linear) replaces the MLP under identical training conditions.

| Model | Parameters | Validation acc. | Test acc. | Gap |
|---|---|---|---|---|
| MLP | 1,707,274 | 51.12% | 51.06% | 32.49 pts |
| CNN | 60,362 | 69.82% | 69.74% | 21.97 pts |

The CNN is +18.68 points more accurate with about 28× fewer parameters, thanks to local receptive fields and weight sharing. It still overfits: validation loss is lowest at epoch 5 (0.8562) and then rises.

### Exercise 3: Regularisation and Generalisation

Dropout and data augmentation are each tested separately against the baseline CNN. Training accuracy is measured in evaluation mode (no dropout or augmentation), so it is directly comparable with test accuracy.

| Model | Train acc. | Validation acc. | Test acc. | Gap |
|---|---|---|---|---|
| Baseline | 91.62% | 69.26% | 69.40% | 22.22 pts |
| Dropout | 76.67% | 70.48% | 71.35% | 5.32 pts |
| Data augmentation | 74.74% | 72.40% | 73.08% | 1.66 pts |

Both methods improve test accuracy and shrink the gap, with augmentation giving the larger gain (+3.68 points over the baseline).

> Note: Exercise 3 and 4 were run on a GPU, where the baseline scores 69.40%. Exercise 2 was run on a CPU and gave 69.74%. The 0.34-point difference is attributed to numerical differences between devices.

### Exercise 4: Effect of Model Width and Depth

| Model | Channels | Parameters | Final train loss | Val acc. | Test acc. |
|---|---|---|---|---|---|
| W1 | 16, 32 | 25,578 | 0.5782 | 68.36% | 68.18% |
| W2 | 32, 64 | 60,362 | 0.2482 | 68.98% | 68.46% |
| W3 | 64, 128 | 157,578 | 0.1397 | 69.88% | 69.88% |
| D1 (= W2) | 32, 64 | 60,362 | 0.2482 | 68.98% | 68.46% |
| D2 | 32, 64, 128 | 113,738 | 0.1095 | 73.04% | 73.10% |
| D3 | 32, 64, 128, 256 | 398,666 | 0.0761 | 74.34% | 74.67% |

Depth helped more than width. D2 beats the wider W3 by 3.22 points with fewer parameters, while D3 adds only a small gain over D2 for about 3.5× the parameters. Single-seed differences of around 1 point should be read with caution.

## Environment and How to Run

Notebooks were developed in **Google Colab** (NVIDIA T4 GPU, except Exercise 2, which ran on CPU) and also work in standard local Jupyter.

**Requirements:** Python 3.10+, `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`.

1. Open each notebook in Colab (or Jupyter).
2. Run all cells in order. CIFAR-10 is downloaded automatically by `torchvision`.
3. Run Exercise 1 first, then Exercise 2. Exercise 2 compares against the saved MLP results (`mlp_results.json`).
