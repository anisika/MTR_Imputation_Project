import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class CRBMMTR(nn.Module):
    def __init__(self, hidden_dim=50, lr=0.01, epochs=100, k=1, random_state=42):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.k = k
        self.random_state = random_state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.W = None
        self.G = None
        self.b = None
        self.c = None

    def fit(self, X, Y):
        torch.manual_seed(self.random_state)
        X_filled = np.nan_to_num(X, nan=0.0)
        Y_filled = np.nan_to_num(Y, nan=0.0)
        
        X_t = torch.tensor(X_filled, dtype=torch.float32).to(self.device)
        Y_t = torch.tensor(Y_filled, dtype=torch.float32).to(self.device)
        
        n_samples, n_features = X_t.shape
        n_targets = Y_t.shape[1]
        
        self.W = nn.Parameter(torch.randn(n_targets, n_features, device=self.device) * 0.01)
        self.G = nn.Parameter(torch.randn(n_targets, self.hidden_dim, device=self.device) * 0.01)
        self.b = nn.Parameter(torch.zeros(n_targets, device=self.device))
        self.c = nn.Parameter(torch.zeros(self.hidden_dim, device=self.device))
        
        optimizer = optim.Adam([self.W, self.G, self.b, self.c], lr=self.lr)
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            
            y_data = Y_t
            h_data_prob = torch.sigmoid(torch.matmul(y_data, self.G) + self.c)
            h_data_sample = torch.bernoulli(h_data_prob)
            
            y_model = y_data
            h_model_sample = h_data_sample
            
            for _ in range(self.k):
                y_model_prob = torch.sigmoid(torch.matmul(h_model_sample, self.G.t()) + 
                                            torch.matmul(X_t, self.W.t()) + self.b)
                y_model = y_model_prob
                h_model_prob = torch.sigmoid(torch.matmul(y_model, self.G) + self.c)
                h_model_sample = torch.bernoulli(h_model_prob)
                
            loss = torch.mean((y_data - y_model)**2)
            loss.backward()
            optimizer.step()
            
        return self

    def predict(self, X):
        X_filled = np.nan_to_num(X, nan=0.0)
        X_t = torch.tensor(X_filled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            y_pred = torch.sigmoid(torch.matmul(X_t, self.W.t()) + self.b)
            return y_pred.cpu().numpy()

    def transform(self, X):
        preds = self.predict(X)
        X_imp = X.copy()
        mask = np.isnan(X)
        X_imp[mask] = preds[mask]
        return X_imp