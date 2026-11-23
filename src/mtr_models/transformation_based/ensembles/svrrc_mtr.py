import numpy as np
from sklearn.svm import SVR
from sklearn.multioutput import RegressorChain
from sklearn.base import BaseEstimator, RegressorMixin

class SVRRCMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_chains=5, C=1.0, epsilon=0.1, gamma='scale', random_state=42):
        self.n_chains = n_chains
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.random_state = random_state
        self.chains_ = []

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        Y_clean = np.nan_to_num(Y, nan=0.0)
        rng = np.random.RandomState(self.random_state)
        
        self.chains_ = []
        for _ in range(self.n_chains):
            base_svr = SVR(C=self.C, epsilon=self.epsilon, gamma=self.gamma)
            chain = RegressorChain(base_svr, order='random', random_state=rng.randint(0, 10000))
            chain.fit(X, Y_clean)
            self.chains_.append(chain)
            
        return self

    def predict(self, X):
        n_samples = X.shape[0]
        n_targets = len(self.chains_[0].order_)
        accumulated_preds = np.zeros((n_samples, n_targets))
        
        for chain in self.chains_:
            accumulated_preds += chain.predict(X)
            
        return accumulated_preds / self.n_chains
