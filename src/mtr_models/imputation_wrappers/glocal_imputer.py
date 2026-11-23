import numpy as np
import torch
import torch.optim as optim
from sklearn.neighbors import kneighbors_graph

class GlocalImputer:
    def __init__(self, n_neighbors=5, lambda_global=0.1, lambda_local=0.1, lr=0.01, epochs=300):
        self.n_neighbors = n_neighbors
        self.lambda_global = lambda_global
        self.lambda_local = lambda_local
        self.lr = lr
        self.epochs = epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, Y=None):
        if Y is None:
            Y = X.copy()
            
        X_filled = np.nan_to_num(X, nan=0.0)
        Y_filled = np.nan_to_num(Y, nan=0.0)
        
        X_t = torch.tensor(X_filled, dtype=torch.float32).to(self.device)
        Y_t = torch.tensor(Y_filled, dtype=torch.float32).to(self.device)
        mask = torch.tensor(~np.isnan(Y), dtype=torch.float32).to(self.device)
        
        A = kneighbors_graph(X_filled, self.n_neighbors, mode='connectivity', include_self=False).toarray()
        A = np.maximum(A, A.T)
        D = np.diag(np.sum(A, axis=1))
        L_mat = torch.tensor(D - A, dtype=torch.float32).to(self.device)
        
        W_ = torch.randn((X.shape[1], Y.shape[1]), requires_grad=True, device=self.device)
        V_ = torch.randn((Y.shape[1], Y.shape[1]), requires_grad=True, device=self.device)
        
        optimizer = optim.Adam([W_, V_], lr=self.lr)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            Y_pred = torch.matmul(torch.matmul(X_t, W_), V_)
            
            loss_fit = torch.sum(mask * (Y_pred - Y_t)**2)
            loss_global = self.lambda_global * torch.sum(W_**2) + self.lambda_global * torch.sum(V_**2)
            loss_local = self.lambda_local * torch.trace(torch.matmul(torch.matmul(Y_pred.t(), L_mat), Y_pred))
            
            loss = loss_fit + loss_global + loss_local
            loss.backward()
            optimizer.step()
            
        self.W_np = W_.detach().cpu().numpy()
        self.V_np = V_.detach().cpu().numpy()
        return self

    def predict(self, X):
        X_filled = np.nan_to_num(X, nan=0.0)
        return np.dot(np.dot(X_filled, self.W_np), self.V_np)

    def transform(self, X):
        preds = self.predict(X)
        X_imp = X.copy()
        mask = np.isnan(X)
        X_imp[mask] = preds[mask]
        return X_imp