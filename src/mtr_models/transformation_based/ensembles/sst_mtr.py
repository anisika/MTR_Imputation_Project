import numpy as np
from sklearn.multioutput import MultiOutputRegressor

class SSTMTR:
    def __init__(self, base_estimator):
        self.base_estimator = base_estimator
        self.layer1_ = None
        self.layer2_ = None

    def fit(self, X, Y):
        self.layer1_ = MultiOutputRegressor(self.base_estimator, n_jobs=1)
        self.layer1_.fit(X, Y)
        Z = self.layer1_.predict(X)
        X_meta = np.hstack((X, Z))
        self.layer2_ = MultiOutputRegressor(self.base_estimator, n_jobs=1)
        self.layer2_.fit(X_meta, Y)
        return self

    def predict(self, X):
        Z = self.layer1_.predict(X)
        X_meta = np.hstack((X, Z))
        return self.layer2_.predict(X_meta)