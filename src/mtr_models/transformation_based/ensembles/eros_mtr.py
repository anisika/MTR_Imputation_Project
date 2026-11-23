import numpy as np
from sklearn.base import clone
from sklearn.multioutput import MultiOutputRegressor

class EROSMTR:
    def __init__(self, base_estimator, n_estimators=10, max_targets_per_model=0.5, random_state=42):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.max_targets = max_targets_per_model
        self.random_state = random_state
        self.models_ = []
        self.subsets_ = []
        self.is_native_multi_ = None

    def fit(self, X, Y):
        n_targets = Y.shape[1]
        max_k = max(1, int(self.max_targets * n_targets))
        rng = np.random.RandomState(self.random_state)
        
        est = clone(self.base_estimator)
        try:
            est.fit(X[:2], Y[:2])
            self.is_native_multi_ = True
        except ValueError:
            self.is_native_multi_ = False
            
        for i in range(self.n_estimators):
            k = rng.randint(1, max_k + 1)
            subset = rng.choice(n_targets, size=k, replace=False)
            
            model = clone(self.base_estimator)
            if not self.is_native_multi_:
                model = MultiOutputRegressor(model, n_jobs=-1)
                
            model.fit(X, Y[:, subset])
                
            self.models_.append(model)
            self.subsets_.append(subset)
            
        est_full = clone(self.base_estimator)
        if not self.is_native_multi_:
            full_model = MultiOutputRegressor(est_full, n_jobs=-1)
        else:
            full_model = est_full
            
        full_model.fit(X, Y)
            
        self.models_.append(full_model)
        self.subsets_.append(np.arange(n_targets))
        
        return self

    def predict(self, X):
        n_targets = self.subsets_[-1].shape[0]
        Y_pred = np.zeros((X.shape[0], n_targets))
        counts = np.zeros(n_targets)
        
        for i in range(len(self.models_)):
            p = self.models_[i].predict(X)
            subset = self.subsets_[i]
            
            if p.ndim == 1:
                p = p.reshape(-1, 1)
                
            Y_pred[:, subset] += p
            counts[subset] += 1
            
        return Y_pred / counts