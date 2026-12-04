# PUSL3123 – Artificial Intelligence & Machine Learning Coursework

This repository contains our group submission for **PUSL3123 (Artificial Intelligence & Machine Learning)**, covering neural network fundamentals, convolutional architectures, optimization dynamics and model capacity trade offs implemented in Python and PyTorch.

## Contributors & Task Allocation

| Team Member | GitHub | Assigned Exercises | Focus Areas |

| **Kumarage Isiwara Didulani** | [@IsiwaraKumarage8](https://github.com/IsiwaraKumarage8) | Exercises 1 & 2 | Multi Layer Perceptron (MLP) training on CIFAR-10 and CNN vs. MLP architecture comparison |
| **Sithuli Somachandra** | (https://github.com/Sithuli313) | Exercises 3 & 4 | Optimizer behavior, loss convergence and network depth/width scaling analysis |


## Repository Structure

PUSL3123-AI-ML-Coursework/
├── Assessment_1/
│   ├── figures/
│   │   ├── exercise_1_mlp_loss.png
│   │   ├── exercise_2_cnn_vs_mlp.png
│   │   ├── exercise_3_bar_chart.png
│   │   ├── exercise_3_losses.png
│   │   ├── exercise_4_analysis.png
│   │   ├── exercise_4_complexity.png
│   │   ├── exercise_4_trainloss.png
│   │   └── exercise_4_width_depth.png
│   └── notebooks/
│       ├── Exercise_1.ipynb
│       ├── Exercise_2.ipynb
│       ├── exercise_3.ipynb
│       └── exercise_4.ipynb
└── README.md

## Dataset and Experimental Setup

CIFAR-10 contains 60,000 colour images (32 × 32 pixels) in 10 classes.

| Setting | Value |

| Data split | 45,000 training, 5,000 validation, 10,000 test |
| Preprocessing | Per-channel normalisation |
| Batch size | 64 |
| Optimiser | Adam, learning rate 0.001 |
| Loss function | Cross-entropy |
| Epochs | 20 |
| Random seed | 42 |

The test set is not used for training.

## Exercises and Key Findings

### Exercise 1: Multi-Layer Perceptron

A three-layer MLP (3,072 → 512 → 256 → 10) provides our first reference point.

| Parameters | Validation accuracy | Test accuracy |
|---|---|---|
| 1,707,274 | 51.12% | 51.06% |

The model overfits clearly: validation loss is lowest early in training and then rises. Flattening the images also removes their explicit spatial layout.

### Exercise 2: Convolutional Neural Network

A CNN with three trainable layers (two convolutional and one linear) replaces the MLP.

| Model | Parameters | Validation accuracy | Test accuracy |
|---|---|---|---|
| MLP | 1,707,274 | 51.12% | 51.06% |
| CNN | 60,362 | 69.26% | 69.40% |

The CNN is much more accurate with about 28 times fewer parameters, helped by local receptive fields and weight sharing. It still overfits.

### Exercise 3: Regularisation and Generalisation

Dropout and data augmentation are each tested separately against the CNN from Exercise 2.

| Model | Training accuracy | Validation accuracy | Test accuracy |
|---|---|---|---|
| Baseline | 90.02% | 69.26% | 69.40% |
| Dropout | 65.33% | 70.48% | 71.35% |
| Data augmentation | 69.68% | 72.40% | 73.08% |

Both methods improve test accuracy, with augmentation giving the larger gain. Training accuracy here is recorded during training, with dropout or augmentation active, so it is not directly comparable with test accuracy.

### Exercise 4: Effect of Width and Depth

| Model | Channels | Parameters | Final training loss | Validation accuracy | Test accuracy |
|---|---|---|---|---|---|
| W1 | 16, 32 | 25,578 | 0.5794 | 68.22% | 67.60% |
| W2 | 32, 64 | 60,362 | 0.2682 | 69.96% | 69.12% |
| W3 | 64, 128 | 157,578 | 0.1870 | 70.16% | 70.79% |
| D1 | 32, 64 | 60,362 | 0.2700 | 69.48% | 69.00% |
| D2 | 32, 64, 128 | 113,738 | 0.1013 | 74.40% | 73.62% |
| D3 | 32, 64, 128, 256 | 398,666 | 0.0785 | 74.66% | 74.85% |

Increasing depth helped more than increasing width. D2 outperforms the wider W3 with fewer parameters, while D3 adds little validation accuracy for a large increase in size. W2 and D1 share one architecture and their small difference comes from a different batch order.

## Environment & How to Run

All notebooks were developed and executed in **Google Colab** using GPU acceleration (NVIDIA T4) and are compatible with standard local Jupyter environments.

### Prerequisites

* Python 3.10+
* PyTorch (`torch`, `torchvision`)
* NumPy, Matplotlib, and Scikit-learn
