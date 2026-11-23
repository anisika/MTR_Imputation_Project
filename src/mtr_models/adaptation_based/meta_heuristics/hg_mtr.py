import numpy as np
from scipy.linalg import svd, sqrtm, inv
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin

class HGMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_components=None, alpha=1.0, random_state=42):
        self.n_components = n_components
        self.alpha = alpha
        self.random_state = random_state
        
    def fit(self, X, Y):
        self.n_targets_ = Y.shape[1]
        n_comps = self.n_components if self.n_components is not None else self.n_targets_
        
        self.X_mean_ = np.mean(X, axis=0)
        self.Y_mean_ = np.mean(Y, axis=0)
        X_c = X - self.X_mean_
        Y_c = Y - self.Y_mean_
        
        cov_Y = Y_c.T @ Y_c + 1e-6 * np.eye(self.n_targets_)
        inv_sqrt_cov_Y = inv(sqrtm(cov_Y).real)
        H_0 = Y_c @ inv_sqrt_cov_Y
        
        U, _, _ = svd(H_0, full_matrices=False)
        H = U[:, :n_comps]
        
        self.projection_model_ = Ridge(alpha=self.alpha, fit_intercept=False)
        self.projection_model_.fit(X_c, H)
        
        X_projected = self.projection_model_.predict(X_c)
        if X_projected.ndim == 1:
            X_projected = X_projected.reshape(-1, 1)
            
        self.regression_model_ = Ridge(alpha=self.alpha, fit_intercept=False)
        self.regression_model_.fit(X_projected, Y_c)
        
        return self

    def predict(self, X):
        X_c = X - self.X_mean_
        X_projected = self.projection_model_.predict(X_c)
        if X_projected.ndim == 1:
            X_projected = X_projected.reshape(-1, 1)
            
        Y_c_pred = self.regression_model_.predict(X_projected)
        return Y_c_pred + self.Y_mean_