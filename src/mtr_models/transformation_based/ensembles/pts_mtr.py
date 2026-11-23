import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.multioutput import MultiOutputRegressor

class PTSMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_partitions=3, random_state=42):
        self.base_estimator = base_estimator
        self.n_partitions = n_partitions
        self.random_state = random_state
        self.models_ = []
        self.partitions_ = []

    def fit(self, X, Y):
        n_targets = Y.shape[1]
        rng = np.random.RandomState(self.random_state)
        
        indices = rng.permutation(n_targets)
        self.partitions_ = np.array_split(indices, min(self.n_partitions, n_targets))
        
        for part in self.partitions_:
            est = clone(self.base_estimator)
            y_part = Y[:, part]
            
            if y_part.ndim == 2 and y_part.shape[1] == 1:
                y_part = y_part.ravel()
                
            try:
                model = est.fit(X, y_part)
            except ValueError:
                model = MultiOutputRegressor(est, n_jobs=1).fit(X, y_part)
                
            self.models_.append(model)
            
        return self

    def predict(self, X):
        n_targets = sum(len(p) for p in self.partitions_)
        Y_pred = np.zeros((X.shape[0], n_targets))
        
        for part, model in zip(self.partitions_, self.models_):
            p = model.predict(X)
            
            if p.ndim == 1:
                p = p.reshape(-1, 1)
                
            Y_pred[:, part] = p
            
        return Y_pred