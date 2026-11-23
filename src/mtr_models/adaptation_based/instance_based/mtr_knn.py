import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class NativeMTRKNN(BaseEstimator, RegressorMixin):
    def __init__(self, n_neighbors=5, weights='distance', metric='minkowski', p=2, n_jobs=-1):
        self.n_neighbors = n_neighbors
        self.weights = weights  
        self.metric = metric
        self.p = p
        self.n_jobs = n_jobs
        self.model_ = None

    def fit(self, X, Y):
        self.model_ = KNeighborsRegressor(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
            p=self.p,
            n_jobs=self.n_jobs
        )
        self.model_.fit(X, Y)
        return self

    def predict(self, X):
        return self.model_.predict(X)