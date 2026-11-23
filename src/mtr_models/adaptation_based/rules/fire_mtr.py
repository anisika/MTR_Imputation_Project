import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

class FIREMTR:
    def __init__(self, n_estimators=100, max_depth=3, alpha=1.0, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.alpha = alpha
        self.random_state = random_state
        self.rf_ = None
        self.ridge_ = None
        self.avg_ = None
        self.enc_ = None

    def fit(self, X, Y):
        self.avg_ = np.mean(Y, axis=0)
        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators, 
            max_depth=self.max_depth, 
            random_state=self.random_state
        )
        self.rf_.fit(X, Y)
        
        leaves = self.rf_.apply(X)
        self.enc_ = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        X_rules = self.enc_.fit_transform(leaves)
        
        self.ridge_ = Ridge(alpha=self.alpha)
        self.ridge_.fit(X_rules, Y - self.avg_)
        return self

    def predict(self, X):
        leaves = self.rf_.apply(X)
        X_rules = self.enc_.transform(leaves)
        return self.ridge_.predict(X_rules) + self.avg_