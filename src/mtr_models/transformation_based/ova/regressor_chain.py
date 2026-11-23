from sklearn.multioutput import RegressorChain
from sklearn.base import BaseEstimator, RegressorMixin

class RCRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, order=None, random_state=42):
        self.base_estimator = base_estimator
        self.order = order
        self.random_state = random_state
        self.model_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.model_ = RegressorChain(self.base_estimator, order=self.order, random_state=self.random_state)
        self.model_.fit(X, Y)
        return self

    def predict(self, X):
        return self.model_.predict(X)