import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.base import BaseEstimator, RegressorMixin
import torch
import torch.nn as nn
import torch.optim as optim

class ConstantImputer:
    def __init__(self, fill_value=0):
        self.imputer = SimpleImputer(strategy='constant', fill_value=fill_value)
        
    def fit(self, X, y=None):
        self.imputer.fit(X)
        return self
        
    def transform(self, X):
        return self.imputer.transform(X)

class MeanImputer:
    def __init__(self):
        self.imputer = SimpleImputer(strategy='mean')
        
    def fit(self, X, y=None):
        self.imputer.fit(X)
        return self
        
    def transform(self, X):
        return self.imputer.transform(X)

class KNNImputing:
    def __init__(self, n_neighbors=5):
        self.imputer = KNNImputer(n_neighbors=n_neighbors)
        
    def fit(self, X, y=None):
        self.imputer.fit(X)
        return self
        
    def transform(self, X):
        return self.imputer.transform(X)

class IterativeSVDImputer:
    def __init__(self, n_components=2, max_iter=10, tol=1e-3):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.col_means_ = None
        self.svd_ = None

    def fit(self, X, y=None):
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        self.svd_ = TruncatedSVD(n_components=min(self.n_components, X.shape[1]-1))
        
        mask = np.isnan(X)
        if not np.any(mask):
            self.svd_.fit(X_filled)
            return self

        for _ in range(self.max_iter):
            X_old = X_filled.copy()
            self.svd_.fit(X_filled)
            X_reconstructed = self.svd_.inverse_transform(self.svd_.transform(X_filled))
            X_filled[mask] = X_reconstructed[mask]
            
            if np.linalg.norm(X_filled[mask] - X_old[mask]) < self.tol:
                break
        return self

    def transform(self, X):
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        mask = np.isnan(X)
        if not np.any(mask):
            return X_filled
            
        for _ in range(self.max_iter):
            X_old = X_filled.copy()
            X_reconstructed = self.svd_.inverse_transform(self.svd_.transform(X_filled))
            X_filled[mask] = X_reconstructed[mask]
            
            if np.linalg.norm(X_filled[mask] - X_old[mask]) < self.tol:
                break
        return X_filled

class SoftImputeImputer:
    def __init__(self, shrinkage=0.1, max_iter=50, tol=1e-3):
        self.shrinkage = shrinkage
        self.max_iter = max_iter
        self.tol = tol
        self.col_means_ = None
        self.V_ = None

    def fit(self, X, y=None):
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        mask = np.isnan(X)
        
        if not np.any(mask):
            _, _, self.V_ = np.linalg.svd(X_filled, full_matrices=False)
            return self

        for _ in range(self.max_iter):
            X_old = X_filled.copy()
            U, S, Vt = np.linalg.svd(X_filled, full_matrices=False)
            S_thresh = np.maximum(S - self.shrinkage, 0)
            X_reconstructed = np.dot(U * S_thresh, Vt)
            
            X_filled[mask] = X_reconstructed[mask]
            
            if np.linalg.norm(X_filled[mask] - X_old[mask]) < self.tol:
                break
                
        self.V_ = Vt
        return self

    def transform(self, X):
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        mask = np.isnan(X)
        if not np.any(mask):
            return X_filled
            
        for _ in range(self.max_iter):
            X_old = X_filled.copy()
            X_reconstructed = np.dot(X_filled @ self.V_.T, self.V_)
            X_filled[mask] = X_reconstructed[mask]
            
            if np.linalg.norm(X_filled[mask] - X_old[mask]) < self.tol:
                break
        return X_filled


class SafeBayesianRidge(BaseEstimator, RegressorMixin):
    def __init__(self):
        self.model = BayesianRidge()
        self.mean_y_ = 0.0
        
    def fit(self, X, y):
        mean_val = np.nanmean(y)
        self.mean_y_ = mean_val if not np.isnan(mean_val) else 0.0
        try:
            self.model.fit(X, y)
        except:
            self.model = None
        return self
        
    def predict(self, X):
        if self.model is None:
            return np.full(X.shape[0], self.mean_y_)
        try:
            pred = self.model.predict(X)
            bad_mask = np.isnan(pred) | np.isinf(pred)
            if np.any(bad_mask):
                pred[bad_mask] = self.mean_y_
            return pred
        except:
            return np.full(X.shape[0], self.mean_y_)



class SafeBayesianRidge(BaseEstimator, RegressorMixin):
    def __init__(self):
        self.model = BayesianRidge()
        self.mean_y_ = 0.0
        
    def fit(self, X, y):
        mean_val = np.nanmean(y)
        self.mean_y_ = mean_val if not np.isnan(mean_val) else 0.0
        try:
            self.model.fit(X, y)
        except:
            self.model = None
        return self
        
    def predict(self, X):
        if self.model is None:
            return np.full(X.shape[0], self.mean_y_)
        try:
            pred = self.model.predict(X)
            bad_mask = np.isnan(pred) | np.isinf(pred)
            if np.any(bad_mask):
                pred[bad_mask] = self.mean_y_
            return pred
        except:
            return np.full(X.shape[0], self.mean_y_)

class MICEImputer:
    def __init__(self, max_iter=10, random_state=42):
        self.max_iter = max_iter
        self.random_state = random_state
        self.imputer = None
        self.col_means_ = None
        self.global_mean_ = 0.0
        
    def fit(self, X, y=None):
        X_safe = np.array(X, copy=True)
        X_safe = np.nan_to_num(X_safe, nan=np.nan, posinf=np.nan, neginf=np.nan)
        
        with np.errstate(all='ignore'):
            self.col_means_ = np.nanmean(X_safe, axis=0)
            col_mins = np.nanmin(X_safe, axis=0)
            col_maxs = np.nanmax(X_safe, axis=0)
            
        self.global_mean_ = np.nanmean(X_safe)
        if np.isnan(self.global_mean_):
            self.global_mean_ = 0.0
            
        self.col_means_ = np.nan_to_num(self.col_means_, nan=self.global_mean_)
        col_mins = np.nan_to_num(col_mins, nan=0.0)
        col_maxs = np.nan_to_num(col_maxs, nan=1.0)
        
        invalid_bounds = col_mins >= col_maxs
        col_mins[invalid_bounds] -= 1e-6
        col_maxs[invalid_bounds] += 1e-6
        
        all_nan_cols = np.all(np.isnan(X_safe), axis=0)
        if np.any(all_nan_cols):
            X_safe[:, all_nan_cols] = self.global_mean_
            
        self.imputer = IterativeImputer(
            estimator=SafeBayesianRidge(),
            max_iter=self.max_iter, 
            random_state=self.random_state,
            min_value=col_mins,
            max_value=col_maxs
        )
            
        self.imputer.fit(X_safe)
        return self
        
    def transform(self, X):
        X_safe = np.array(X, copy=True)
        X_safe = np.nan_to_num(X_safe, nan=np.nan, posinf=np.nan, neginf=np.nan)
        
        all_nan_cols = np.all(np.isnan(X_safe), axis=0)
        if np.any(all_nan_cols):
            for idx in np.where(all_nan_cols)[0]:
                X_safe[:, idx] = self.col_means_[idx]
                
        X_filled = self.imputer.transform(X_safe)
        
        bad_mask = np.isnan(X_filled) | np.isinf(X_filled)
        if np.any(bad_mask):
            X_filled[bad_mask] = self.global_mean_
            
        return X_filled

    
class MissForestImputer:
    def __init__(self, max_iter=5, random_state=42):
        rf = RandomForestRegressor(n_estimators=30, max_depth=15, random_state=random_state, n_jobs=-1)
        self.imputer = IterativeImputer(estimator=rf, max_iter=max_iter, random_state=random_state)
        
    def fit(self, X, y=None):
        self.imputer.fit(X)
        return self
        
    def transform(self, X):
        return self.imputer.transform(X)

class DAEImputer:
    def __init__(self, hidden_dim=64, epochs=50, lr=0.01, random_state=42):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        torch.manual_seed(random_state)
        self.model = None
        self.col_means_ = None

    def fit(self, X, y=None):
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        
        input_dim = X.shape[1]
        self.model = nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, input_dim)
        )
        self.model.train()
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        X_tensor = torch.FloatTensor(X_filled)
        M_tensor = torch.FloatTensor(1 - np.isnan(X).astype(float))
        
        for _ in range(self.epochs):
            optimizer.zero_grad()
            noise = torch.randn_like(X_tensor) * 0.1
            outputs = self.model(X_tensor + noise)

            loss = torch.sum(((outputs - X_tensor) * M_tensor)**2) / (torch.sum(M_tensor) + 1e-8)
            loss.backward()
            optimizer.step()
        return self

    def transform(self, X):
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        X_tensor = torch.FloatTensor(X_filled)
        
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_tensor).numpy()
            
        mask = np.isnan(X)
        X_filled[mask] = preds[mask]
        return X_filled

class GAINImputer:
    def __init__(self, batch_size=64, hint_rate=0.9, alpha=100, epochs=100, random_state=42):
        self.batch_size = batch_size
        self.hint_rate = hint_rate
        self.alpha = alpha
        self.epochs = epochs
        torch.manual_seed(random_state)
        self.G = None
        self.col_means_ = None

    def fit(self, X, y=None):
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        dim = X.shape[1]
        
        self.G = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim))
        D = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim), nn.Sigmoid())
        
        opt_G = optim.Adam(self.G.parameters(), lr=0.01)
        opt_D = optim.Adam(D.parameters(), lr=0.01)
        
        M = 1 - np.isnan(X).astype(float)
        
        X_tensor = torch.FloatTensor(X_filled)
        M_tensor = torch.FloatTensor(M)
        n_samples = X.shape[0]
        
        self.G.train()
        D.train()
        
        for _ in range(self.epochs):
            indices = np.random.permutation(n_samples)
            for start_idx in range(0, n_samples, self.batch_size):
                idx = indices[start_idx:start_idx + self.batch_size]
                
                X_batch = X_tensor[idx]
                M_batch = M_tensor[idx]

                opt_D.zero_grad()
                Z = torch.rand_like(X_batch)
                X_hat = X_batch * M_batch + Z * (1 - M_batch)
                H = M_batch * (torch.rand_like(M_batch) < self.hint_rate).float()
                
                G_sample = self.G(torch.cat([X_hat, M_batch], dim=1))
                X_tilde = X_batch * M_batch + G_sample * (1 - M_batch)
                
                D_prob = D(torch.cat([X_tilde.detach(), H], dim=1)) 
                
                D_loss = -torch.mean(M_batch * torch.log(D_prob + 1e-8) + (1 - M_batch) * torch.log(1 - D_prob + 1e-8))
                D_loss.backward()
                opt_D.step()
                
                opt_G.zero_grad()
                G_sample = self.G(torch.cat([X_hat, M_batch], dim=1))
                X_tilde = X_batch * M_batch + G_sample * (1 - M_batch)
                
                D_prob = D(torch.cat([X_tilde, H], dim=1))
                
                G_loss_temp = -torch.mean((1 - M_batch) * torch.log(D_prob + 1e-8))
                MSE_loss = torch.sum(((M_batch * X_batch - M_batch * G_sample)**2)) / (torch.sum(M_batch) + 1e-8)
                G_loss = G_loss_temp + self.alpha * MSE_loss
                G_loss.backward()
                opt_G.step()
                
        return self

    def transform(self, X):
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        M = 1 - np.isnan(X).astype(float)
        
        X_tensor = torch.FloatTensor(X_filled)
        M_tensor = torch.FloatTensor(M)
        
        self.G.eval()
        with torch.no_grad():
            Z = torch.rand_like(X_tensor)
            X_hat = X_tensor * M_tensor + Z * (1 - M_tensor)
            G_sample = self.G(torch.cat([X_hat, M_tensor], dim=1)).numpy()
            
        mask = np.isnan(X)
        X_filled[mask] = G_sample[mask]
        return X_filled