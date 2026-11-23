import numpy as np
import torch
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class FCMTLMTR:
    def __init__(self, n_clusters=3, lambda_reg=0.1, lr=0.01, epochs=800):
        self.n_clusters = n_clusters
        self.lambda_reg = lambda_reg
        self.lr = lr
        self.epochs = epochs
        self.W_ = None
        self.scaler_X = StandardScaler()
        self.scaler_Y = StandardScaler()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def fit(self, X, Y):
        X_scaled = self.scaler_X.fit_transform(X)
        Y_scaled = self.scaler_Y.fit_transform(Y)
        
        n_features = X_scaled.shape[1]
        n_targets = Y_scaled.shape[1]
        n_clusters = min(self.n_clusters, n_targets)
        
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        Y_t = torch.tensor(Y_scaled, dtype=torch.float32, device=self.device)
        
        init_scale = 1.0 / np.sqrt(n_features)
        
        W = torch.randn((n_features, n_targets), device=self.device) * init_scale
        W.requires_grad = True
        
        C = torch.randn((n_features, n_clusters), device=self.device) * init_scale
        C.requires_grad = True
        
        optimizer = optim.Adam([W, C], lr=self.lr, weight_decay=1e-4)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            Y_pred = torch.matmul(X_t, W)
            loss_fit = torch.mean((Y_t - Y_pred) ** 2)
            
            diff = W.unsqueeze(2) - C.unsqueeze(1)
            loss_reg = torch.sum(torch.min(torch.sum(diff ** 2, dim=0), dim=1)[0])
            
            loss = loss_fit + self.lambda_reg * loss_reg
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_([W, C], max_norm=5.0)
            optimizer.step()
            
        self.W_ = W.detach().cpu().numpy()
        return self

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        Y_pred_scaled = np.dot(X_scaled, self.W_)
        return self.scaler_Y.inverse_transform(Y_pred_scaled)