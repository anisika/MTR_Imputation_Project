import numpy as np
from sklearn.multioutput import RegressorChain

class ERCRegressor:
    def __init__(self, base_estimator, n_chains=10, random_state=42):
        self.base_estimator = base_estimator
        self.n_chains = n_chains
        self.random_state = random_state
        self.chains = []

    def fit(self, X, Y):
        rng = np.random.RandomState(self.random_state)
        seeds = rng.randint(0, 100000, size=self.n_chains)
        self.chains = []
        for seed in seeds:
            chain = RegressorChain(self.base_estimator, order='random', random_state=seed)
            chain.fit(X, Y)
            self.chains.append(chain)
        return self

    def predict(self, X):
        predictions = []
        for chain in self.chains:
            predictions.append(chain.predict(X))
        return np.mean(predictions, axis=0)