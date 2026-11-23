import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin

class PMMMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_components=3, alpha=1.0, random_state=42):
        self.n_components = n_components
        self.alpha = alpha
        self.random_state = random_state
        self.gmm_ = None
        self.experts_ = []

    def fit(self, X, Y):
        self.gmm_ = GaussianMixture(n_components=self.n_components, random_state=self.random_state)
        self.gmm_.fit(X)
        
        weights = self.gmm_.predict_proba(X)
        self.experts_ = []
        
        for i in range(self.n_components):
            expert = Ridge(alpha=self.alpha)
            sample_weights = weights[:, i]
            
            if np.sum(sample_weights) > 1e-4:
                expert.fit(X, Y, sample_weight=sample_weights)
            else:
                expert.fit(X, Y)
            self.experts_.append(expert)
            
        return self

    def predict(self, X):
        weights = self.gmm_.predict_proba(X)
        preds = np.zeros((X.shape[0], self.experts_[0].coef_.shape[0] if len(self.experts_[0].coef_.shape) > 1 else 1))
        
        for i, expert in enumerate(self.experts_):
            expert_pred = expert.predict(X)
            if expert_pred.ndim == 1:
                expert_pred = expert_pred.reshape(-1, 1)
            preds += weights[:, i:i+1] * expert_pred
            
        return preds