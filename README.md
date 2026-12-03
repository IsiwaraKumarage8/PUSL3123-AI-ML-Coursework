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

## Exercise Breakdown & Key Findings

### Exercise 1: Multi-Layer Perceptron (MLP) on CIFAR-10

* **Notebook:** [`Assessment_1/notebooks/Exercise_1.ipynb`](https://www.google.com/search?q=Assessment_1/notebooks/Exercise_1.ipynb)
* **Output Figure:** `Assessment_1/figures/exercise_1_mlp_loss.png`
* **Summary:** Built and trained a baseline Multi-Layer Perceptron (MLP) on flattened image inputs from the CIFAR-10 dataset. Tracked training and validation loss curves across epochs to establish baseline classification performance and observe how fully connected layers handle raw pixel representations.

### Exercise 2: Convolutional Neural Network (CNN) vs. MLP Comparison

* **Notebook:** [`Assessment_1/notebooks/Exercise_2.ipynb`](https://www.google.com/search?q=Assessment_1/notebooks/Exercise_2.ipynb)
* **Output Figure:** `Assessment_1/figures/exercise_2_cnn_vs_mlp.png`
* **Summary:** Designed a Convolutional Neural Network (CNN) and benchmarked it directly against the Exercise 1 MLP under matched training conditions. The comparison highlights how spatial feature extraction via convolutional and pooling layers improves generalization and test accuracy while reducing parameter inefficiency on image data.

### Exercise 3: Optimization & Loss Convergence Analysis

* **Notebook:** [`Assessment_1/notebooks/exercise_3.ipynb`](https://www.google.com/search?q=Assessment_1/notebooks/exercise_3.ipynb)
* **Output Figures:** `Assessment_1/figures/exercise_3_losses.png`, `Assessment_1/figures/exercise_3_bar_chart.png`
* **Summary:** Investigated how different optimization strategies and training configurations influence gradient descent stability, convergence speed, and final classification metrics across training runs.

### Exercise 4: Network Width, Depth & Model Complexity Trade-offs

* **Notebook:** [`Assessment_1/notebooks/exercise_4.ipynb`](https://www.google.com/search?q=Assessment_1/notebooks/exercise_4.ipynb)
* **Output Figures:** `Assessment_1/figures/exercise_4_width_depth.png`, `Assessment_1/figures/exercise_4_trainloss.png`, `Assessment_1/figures/exercise_4_complexity.png`, `Assessment_1/figures/exercise_4_analysis.png`
* **Summary:** Evaluated how scaling network depth (number of layers) and width (hidden units per layer) affects representational capacity, training loss trajectories, computational complexity, and overfitting behavior.

---

## Environment & How to Run

All notebooks were developed and executed in **Google Colab** using GPU acceleration (NVIDIA T4) and are compatible with standard local Jupyter environments.

### Prerequisites

* Python 3.10+
* PyTorch (`torch`, `torchvision`)
* NumPy, Matplotlib, and Scikit-learn
