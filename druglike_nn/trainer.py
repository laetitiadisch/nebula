import logging

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split


class Trainer:
    """Model training and evaluation with early stopping."""

    def __init__(
        self,
        model: nn.Module,
        learn_rate=0.01,
        patience=5,
        min_delta=1e-2,
        max_epochs=1000,
    ):
        self.model = model
        self.loss_fn = nn.BCELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learn_rate)
        self.patience = patience
        self.min_delta = min_delta
        self.max_epochs = max_epochs

    def train(self, X: torch.Tensor, y: torch.Tensor, test_fraction=0.2):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_fraction, random_state=42
        )

        best_test_loss = float("inf")
        epochs_no_improve = 0

        for epoch in range(self.max_epochs):
            self.optimizer.zero_grad()
            outputs = self.model(X)
            loss = self.loss_fn(outputs, y)
            loss.backward()
            self.optimizer.step()

            with torch.no_grad():
                test_loss = self.loss_fn(self.model(X_test), y_test).item()

            if epoch % 10 == 0:
                logging.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")

            if test_loss + self.min_delta < best_test_loss:
                best_test_loss = test_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                logging.info(f"Early stopping triggered at epoch {epoch}")
                break

    def evaluate(self, X: torch.Tensor, y: torch.Tensor):
        with torch.no_grad():
            preds = (self.model(X) > 0.5).float()
            accuracy = (preds == y).sum() / y.size(0)
            logging.info(f"Training accuracy: {accuracy.item():.2f}")
            return accuracy.item()