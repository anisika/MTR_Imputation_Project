import numpy as np
import torch
import torch.optim as optim
from sklearn.kernel_approximation import Nystroem
from sklearn.base import BaseEstimator, RegressorMixin 

class MTRSVR(BaseEstimator, RegressorMixin):
    def __init__(self, C=1.0, epsilon=0.1, gamma=1.0, n_components=100, lr=0.01, epochs=200, random_state=42):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.n_components = n_components
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state
        self.nystroem_ = None
        self.weights_ = None
        self.bias_ = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, Y=None):
        if Y is None:
            Y = X.copy()
            
        X_filled = np.nan_to_num(X, nan=0.0)
        Y_filled = np.nan_to_num(Y, nan=0.0)
        
        self.nystroem_ = Nystroem(
            gamma=self.gamma, 
            n_components=min(X_filled.shape[0], self.n_components), 
            random_state=self.random_state
        )
        X_trans = self.nystroem_.fit_transform(X_filled)
        
        X_t = torch.tensor(X_trans, dtype=torch.float32).to(self.device)
        Y_t = torch.tensor(Y_filled, dtype=torch.float32).to(self.device)
        
        n_samples, n_targets = Y_filled.shape
        n_features = X_trans.shape[1]
        
        W = torch.zeros((n_features, n_targets), requires_grad=True, dtype=torch.float32, device=self.device)
        b = torch.zeros(n_targets, requires_grad=True, dtype=torch.float32, device=self.device)
        
        optimizer = optim.Adam([W, b], lr=self.lr)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            Y_pred = torch.matmul(X_t, W) + b
            
            reg_loss = 0.5 * torch.sum(W ** 2)
            diff_norm = torch.norm(Y_t - Y_pred, p=2, dim=1)
            eps_loss = torch.sum(torch.relu(diff_norm - self.epsilon))
            
            loss = reg_loss + self.C * eps_loss
            loss.backward()
            optimizer.step()
            
        self.weights_ = W.detach().cpu().numpy()
        self.bias_ = b.detach().cpu().numpy()
        return self

    def predict(self, X):
        X_filled = np.nan_to_num(X, nan=0.0)
        X_trans = self.nystroem_.transform(X_filled)
        return np.dot(X_trans, self.weights_) + self.bias_

    def transform(self, X):
        preds = self.predict(X)
        X_imp = X.copy()
        mask = np.isnan(X)
        X_imp[mask] = preds[mask]
        return X_imp