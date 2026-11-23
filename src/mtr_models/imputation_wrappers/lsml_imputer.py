import numpy as np
import torch
import torch.optim as optim

class LSMLImputer:
    def __init__(self, lambda_reg=0.1, lr=0.01, epochs=500):
        self.lambda_reg = lambda_reg
        self.lr = lr
        self.epochs = epochs
        self.W_np = None
        self.b_np = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, Y=None):
        if Y is None:
            Y = X.copy()
            
        X_filled = np.nan_to_num(X, nan=0.0)
        Y_filled = np.nan_to_num(Y, nan=0.0)
        
        X_t = torch.tensor(X_filled, dtype=torch.float32).to(self.device)
        Y_t = torch.tensor(Y_filled, dtype=torch.float32).to(self.device)
        mask = torch.tensor(~np.isnan(Y), dtype=torch.float32).to(self.device)
        
        W_ = torch.zeros((X.shape[1], Y.shape[1]), requires_grad=True, device=self.device)
        b_ = torch.zeros(Y.shape[1], requires_grad=True, device=self.device)
        
        optimizer = optim.Adam([W_, b_], lr=self.lr)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            Y_pred = torch.matmul(X_t, W_) + b_
            loss_fit = torch.sum(mask * (Y_pred - Y_t)**2)
            loss_l1 = self.lambda_reg * torch.sum(torch.abs(W_))
            
            loss = loss_fit + loss_l1
            loss.backward()
            optimizer.step()
            
        self.W_np = W_.detach().cpu().numpy()
        self.b_np = b_.detach().cpu().numpy()
        return self

    def predict(self, X):
        X_filled = np.nan_to_num(X, nan=0.0)
        return np.dot(X_filled, self.W_np) + self.b_np

    def transform(self, X):
        preds = self.predict(X)
        X_imp = X.copy()
        mask = np.isnan(X)
        X_imp[mask] = preds[mask]
        return X_imp