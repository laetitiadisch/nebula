import pandas as pd

import torch
from sklearn.preprocessing import StandardScaler

class DatasetPreparer:
    """Prepare tensors for PyTorch model training."""

    def __init__(self):
        self.scaler = StandardScaler()

    def prepare(self, df: pd.DataFrame):
        X = torch.tensor(list(df["features"].values), dtype=torch.float32)
        y = torch.tensor(df["drug_like"].values, dtype=torch.float32).unsqueeze(1)

        # normalize features
        X = torch.tensor(self.scaler.fit_transform(X), dtype=torch.float32)
        return X, y
