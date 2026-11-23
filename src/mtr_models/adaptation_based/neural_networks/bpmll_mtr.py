import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class PairwiseMTRLoss(nn.Module):
    def __init__(self, alpha=0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.alpha = alpha

    def forward(self, y_pred, y_true):
        mse_loss = self.mse(y_pred, y_true)
        diff_true = y_true.unsqueeze(2) - y_true.unsqueeze(1)
        diff_pred = y_pred.unsqueeze(2) - y_pred.unsqueeze(1)
        mask = (diff_true > 0).float()
        rank_loss = torch.sum(torch.exp(-diff_pred) * mask) / (torch.sum(mask) + 1e-8)
        return mse_loss + self.alpha * rank_loss

class BPMLLRegressor:
    def __init__(self, hidden_layer_sizes=(100,), alpha=0.1, lr=0.01, epochs=200):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.lr = lr
        self.epochs = epochs
        self.model_ = None

    def fit(self, X, Y):
        X_t = torch.tensor(X, dtype=torch.float32)
        Y_t = torch.tensor(Y, dtype=torch.float32)
        
        layers = []
        input_dim = X.shape[1]
        for h in self.hidden_layer_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.Tanh())
            input_dim = h
        layers.append(nn.Linear(input_dim, Y.shape[1]))
        
        self.model_ = nn.Sequential(*layers)
        optimizer = optim.Adam(self.model_.parameters(), lr=self.lr)
        criterion = PairwiseMTRLoss(alpha=self.alpha)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            output = self.model_(X_t)
            loss = criterion(output, Y_t)
            loss.backward()
            optimizer.step()
            
        return self

    def predict(self, X):
        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return self.model_(X_t).numpy()