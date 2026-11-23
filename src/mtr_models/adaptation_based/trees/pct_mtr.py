import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class PCTMTR(BaseEstimator, RegressorMixin):
    def __init__(self, max_depth=None, min_samples_split=2, random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.model_ = None
        self.y_mean_ = None
        self.y_std_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.y_mean_ = np.mean(Y, axis=0)
        self.y_std_ = np.std(Y, axis=0)
        self.y_std_[self.y_std_ == 0] = 1.0
        
        Y_norm = (Y - self.y_mean_) / self.y_std_
        
        self.model_ = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state
        )
        self.model_.fit(X, Y_norm)
        
        return self

    def predict(self, X):
        Y_pred_norm = self.model_.predict(X)
        if Y_pred_norm.ndim == 1:
            Y_pred_norm = Y_pred_norm.reshape(-1, 1)
            
        return Y_pred_norm * self.y_std_ + self.y_mean_