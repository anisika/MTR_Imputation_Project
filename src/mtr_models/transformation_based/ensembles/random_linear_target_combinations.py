import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler

class RandomLinearTargetCombinations(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_combinations=None, random_state=42, n_jobs=-1):
        self.base_estimator_template = base_estimator
        self.base_estimator = None
        self.n_combinations = n_combinations
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.projection_matrix_ = None
        self.inverse_projection_matrix_ = None
        self.scaler_ = None

    def fit(self, X, Y):
        self.base_estimator = MultiOutputRegressor(self.base_estimator_template, n_jobs=self.n_jobs)
        self.scaler_ = MinMaxScaler()
        Y_scaled = self.scaler_.fit_transform(Y)
        
        rng = np.random.RandomState(self.random_state)
        n_targets = Y_scaled.shape[1]
        n_cols = self.n_combinations if self.n_combinations else n_targets
        
        self.projection_matrix_ = rng.rand(n_targets, n_cols)
        self.inverse_projection_matrix_ = np.linalg.pinv(self.projection_matrix_)
        
        Y_projected = Y_scaled @ self.projection_matrix_
        self.base_estimator.fit(X, Y_projected)
        return self

    def predict(self, X):
        Y_pred_projected = self.base_estimator.predict(X)
        Y_pred_scaled = Y_pred_projected @ self.inverse_projection_matrix_
        return self.scaler_.inverse_transform(Y_pred_scaled)