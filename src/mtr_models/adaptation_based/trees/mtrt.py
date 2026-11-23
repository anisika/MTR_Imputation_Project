import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

class CovarianceAwareMTRT:
    def __init__(self, max_depth=None, min_samples_split=2, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.tree_ = None
        self.L_ = None
        self.L_inv_ = None

    def fit(self, X, Y):
        n_samples, n_targets = Y.shape
        C = np.cov(Y, rowvar=False)

        if n_targets > 1:
            ridge_alpha = max(1e-6, 1e-4 * np.trace(C) / n_targets)
            C += np.eye(n_targets) * ridge_alpha
            C_inv = np.linalg.inv(C)

            self.L_ = np.linalg.cholesky(C_inv)
            self.L_inv_ = np.linalg.inv(self.L_)
            
            Y_transformed = Y @ self.L_
        else:
            self.L_ = np.eye(1)
            self.L_inv_ = np.eye(1)
            Y_transformed = Y
            
        self.tree_ = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state
        )
        self.tree_.fit(X, Y_transformed)
        return self

    def predict(self, X):
        Y_pred_transformed = self.tree_.predict(X)
        if Y_pred_transformed.ndim == 1:
            Y_pred_transformed = Y_pred_transformed.reshape(-1, 1)
            
        Y_pred = Y_pred_transformed @ self.L_inv_
        return Y_pred

class CovarianceAwareMTRF:
    def __init__(self, n_estimators=50, max_depth=None, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.forest_ = None
        self.L_ = None
        self.L_inv_ = None

    def fit(self, X, Y):
        n_samples, n_targets = Y.shape
        C = np.cov(Y, rowvar=False)
        
        if n_targets > 1:
            ridge_alpha = max(1e-6, 1e-4 * np.trace(C) / n_targets)
            C += np.eye(n_targets) * ridge_alpha
            C_inv = np.linalg.inv(C)
            
            self.L_ = np.linalg.cholesky(C_inv)
            self.L_inv_ = np.linalg.inv(self.L_)
            
            Y_transformed = Y @ self.L_
        else:
            self.L_ = np.eye(1)
            self.L_inv_ = np.eye(1)
            Y_transformed = Y
            
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        self.forest_.fit(X, Y_transformed)
        return self

    def predict(self, X):
        Y_pred_transformed = self.forest_.predict(X)
        if Y_pred_transformed.ndim == 1:
            Y_pred_transformed = Y_pred_transformed.reshape(-1, 1)
            
        Y_pred = Y_pred_transformed @ self.L_inv_
        return Y_pred