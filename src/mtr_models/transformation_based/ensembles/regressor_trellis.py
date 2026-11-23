import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.multioutput import MultiOutputRegressor

class RegressorTrellis(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, max_neighbors=3, max_iter=10, tol=1e-4, n_jobs=-1):
        self.base_estimator = base_estimator
        self.max_neighbors = max_neighbors
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.models_ = {}
        self.init_model_ = None
        self.neighbors_ = {}
        self.n_targets_ = 0

    def fit(self, X, Y):
        if not isinstance(Y, np.ndarray):
            Y = np.array(Y)
            
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n_samples, self.n_targets_ = Y.shape
        
        corr_matrix = np.atleast_2d(np.abs(np.corrcoef(Y, rowvar=False)))
        np.fill_diagonal(corr_matrix, 0) 
        
        self.init_model_ = MultiOutputRegressor(self.base_estimator, n_jobs=self.n_jobs)
        self.init_model_.fit(X, Y)
        
        for j in range(self.n_targets_):
            if self.n_targets_ - 1 <= self.max_neighbors:
                top_k = np.argsort(corr_matrix[j])[::-1][:self.n_targets_-1]
            else:
                top_k = np.argsort(corr_matrix[j])[::-1][:self.max_neighbors]
                
            self.neighbors_[j] = top_k
            
            if len(top_k) > 0:
                X_augmented = np.hstack([X, Y[:, top_k]])
            else:
                X_augmented = X
                
            trellis_model = clone(self.base_estimator)
            trellis_model.fit(X_augmented, Y[:, j])
            self.models_[j] = trellis_model
            
        return self

    def predict(self, X):
        Y_pred = self.init_model_.predict(X)
        
        for iteration in range(self.max_iter):
            Y_old = Y_pred.copy()
            
            for j in range(self.n_targets_):
                top_k = self.neighbors_[j]
                if len(top_k) > 0:
                    X_augmented = np.hstack([X, Y_old[:, top_k]])
                else:
                    X_augmented = X
                    
                Y_pred[:, j] = self.models_[j].predict(X_augmented)
                
            diff = np.linalg.norm(Y_pred - Y_old) / (np.linalg.norm(Y_old) + 1e-8)
            if diff < self.tol:
                break
                
        return Y_pred