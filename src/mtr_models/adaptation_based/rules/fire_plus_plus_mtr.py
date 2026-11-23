import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse

class FIREPlusPlusMTR:
    def __init__(self, n_estimators=100, max_depth=3, alpha=1.0, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.alpha = alpha
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.rf_ = None
        self.ridge_ = None
        self.avg_ = None
        self.enc_ = None

    def fit(self, X, Y):
        self.avg_ = np.mean(Y, axis=0)
        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        self.rf_.fit(X, Y)
        
        leaves = self.rf_.apply(X)
        self.enc_ = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        X_rules = self.enc_.fit_transform(leaves)
        
        X_sparse = sparse.csr_matrix(X)
        X_combined = sparse.hstack((X_sparse, X_rules))
        
        self.ridge_ = Ridge(alpha=self.alpha)
        self.ridge_.fit(X_combined, Y - self.avg_)
        return self

    def predict(self, X):
        leaves = self.rf_.apply(X)
        X_rules = self.enc_.transform(leaves)
        
        X_sparse = sparse.csr_matrix(X)
        X_combined = sparse.hstack((X_sparse, X_rules))
        
        return self.ridge_.predict(X_combined) + self.avg_