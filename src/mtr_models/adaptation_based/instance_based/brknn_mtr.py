import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class BRkNNMTR(BaseEstimator, RegressorMixin):
    def __init__(self, k=5, weights='uniform', n_jobs=-1):
        self.k = k
        self.weights = weights
        self.n_jobs = n_jobs

        self.model_ = KNeighborsRegressor(
            n_neighbors=self.k, 
            weights=self.weights, 
            n_jobs=self.n_jobs
        )

    def fit(self, X, Y):
        self.model_.fit(X, Y)
        return self

    def predict(self, X):
        return self.model_.predict(X)