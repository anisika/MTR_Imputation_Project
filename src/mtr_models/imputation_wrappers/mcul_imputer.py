import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics.pairwise import rbf_kernel

class MCULImputer:
    def __init__(self, n_unobserved=2, lambda0=0.1, lambda1=1.0, lambda2=0.1, lambda3=0.1, lambda4=0.01, lr=0.01, epochs=200):
        self.n_unobserved = n_unobserved
        self.lambda0 = lambda0
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda4 = lambda4
        self.lr = lr
        self.epochs = epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, Y=None):
        if Y is None:
            Y = X.copy()
            
        self.q_ = Y.shape[1]
        
        X_filled = np.nan_to_num(X, nan=0.0)
        Y_filled = np.nan_to_num(Y, nan=0.0)
        
        X_t = torch.tensor(X_filled, dtype=torch.float32).to(self.device)
        Y_t = torch.tensor(Y_filled, dtype=torch.float32).to(self.device)
        mask = torch.tensor(~np.isnan(Y), dtype=torch.float32).to(self.device)
        
        n, d = X.shape
        l = self.q_ + self.n_unobserved
        
        S_np = rbf_kernel(np.hstack((X_filled, Y_filled)))
        S = torch.tensor(S_np, dtype=torch.float32).to(self.device)
        
        W_ = torch.randn((d, l), requires_grad=True, device=self.device)
        H_ = torch.rand((n, l), requires_grad=True, device=self.device)
        C_ = torch.randn((l, l), requires_grad=True, device=self.device)
        
        optimizer = optim.Adam([W_, H_, C_], lr=self.lr)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            
            loss_fit = 0.5 * torch.sum((torch.matmul(X_t, W_) - torch.matmul(H_, C_))**2)
            loss_H_sim = 0.25 * self.lambda0 * torch.sum((S - torch.matmul(H_, H_.t()))**2)
            loss_obs = 0.5 * self.lambda1 * torch.sum(mask * (H_[:, :self.q_] - Y_t)**2)
            loss_C = 0.5 * self.lambda2 * torch.sum((torch.matmul(H_, C_) - H_)**2)
            
            L_mat = torch.matmul(H_.t(), H_)
            D = torch.diag(torch.sum(L_mat, dim=1))
            Laplacian = D - L_mat
            loss_W_lap = 0.5 * self.lambda3 * torch.trace(torch.matmul(torch.matmul(W_, Laplacian), W_.t()))
            loss_W_l1 = self.lambda4 * torch.sum(torch.abs(W_))
            
            loss = loss_fit + loss_H_sim + loss_obs + loss_C + loss_W_lap + loss_W_l1
            loss.backward()
            optimizer.step()
            
            with torch.no_grad():
                H_.clamp_(0, 1)
                
        self.W_np = W_.detach().cpu().numpy()
        return self

    def predict(self, X):
        X_filled = np.nan_to_num(X, nan=0.0)
        preds = np.dot(X_filled, self.W_np)
        return np.clip(preds[:, :self.q_], 0, 1)

    def transform(self, X):
        preds = self.predict(X)
        X_imp = X.copy()
        mask = np.isnan(X)
        X_imp[mask] = preds[mask]
        return X_imp