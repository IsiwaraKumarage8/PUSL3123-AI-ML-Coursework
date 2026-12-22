# PUSL3123 Assessment 2 — Facial Expression Recognition Using Deep Learning (Group 117)

## Folder Structure
- `notebooks/`: Exploratory analysis, baseline training, and ablation notebooks
- `src/`: Modular Python scripts (`data.py`, `model.py`, `train.py`, `evaluate.py`, `realtime_fer.py`)
- `models/`: Saved final model weights (`best_model.pth`)
- `figures/`: Training curves, confusion matrices, and comparison plots
- `results/`: Fixed stratified split file (`split_seed42.json`) and experiment metrics

## Setup & Execution
Run all commands from inside the `Assessment_2/` directory:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt