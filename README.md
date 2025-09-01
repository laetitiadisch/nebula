# Nebula: Molecule Drug-Like Prediction

This repository houses a Neural Network using PyTorch to predict whether a molecule is drug-like (pIC50>6) based on its chemical structure, to help prioritize it for clinical trials.

---

## Features
- Predict drug-likeness of molecules from SMILES strings.
- Automatic featurization using RDKit descriptors.
- Training with PyTorch and early stopping.
- Logs training metrics to `training.log` with epoch-wise losses.

---

## Requirements
- Python >= 3.9
- torch
- pandas
- scikit-learn
- rdkit-pypi
- kaggle

Install dependencies with:
```bash
pip install torch pandas scikit-learn rdkit-pypi kaggle
```
---

## Installation
You will need to setup your Kaggle API token:
1. Go to https://www.kaggle.com/account
2. Create an API token and download `kaggle.json`.
3. Place `kaggle.json` in the folder: ~/.kaggle/

--- 

## Usage 
Run the main training script with:

```bash
python3 druglike_nn/main.py
```

This will:
1. Download the Kaggle dataset
2. Featurize molecules
3. Train the Neural Network
4. Log training metrics in training.log

---

## Example Output

```bash
Final Training Accuracy: 0.94
```
