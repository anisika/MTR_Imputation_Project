import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class ETROSMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=100, subset_size=0.75, ros_rate=0.3, random_state=42):
        self.n_estimators = n_estimators
        self.subset_size = subset_size
        self.ros_rate = ros_rate
        self.random_state = random_state
        self.models_ = []
        self.subsets_ = []

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        
        n_samples, n_targets = Y.shape
        k = max(1, int(n_targets * self.subset_size))
        rng = np.random.RandomState(self.random_state)
        
        self.models_ = []
        self.subsets_ = []
        
        for i in range(self.n_estimators):
            seed = self.random_state + i
            local_rng = np.random.RandomState(seed)
            subset = local_rng.choice(n_targets, size=k, replace=False)
            
            Y_sub = Y[:, subset]
            
            means = np.mean(Y_sub, axis=0)
            stds = np.std(Y_sub, axis=0)
            stds[stds == 0] = 1.0
            z_scores = np.abs((Y_sub - means) / stds)
            
            tail_mask = np.any(z_scores > 1.0, axis=1)
            tail_indices = np.where(tail_mask)[0]
            
            if len(tail_indices) > 0:
                n_over = int(n_samples * self.ros_rate)
                ros_indices = local_rng.choice(tail_indices, size=n_over, replace=True)
                all_indices = np.concatenate((np.arange(n_samples), ros_indices))
            else:
                all_indices = np.arange(n_samples)
                
            X_ros = X[all_indices]
            Y_ros = Y_sub[all_indices]
            
            model = ExtraTreesRegressor(n_estimators=1, random_state=seed, bootstrap=False)
            model.fit(X_ros, Y_ros)
            
            self.models_.append(model)
            self.subsets_.append(subset)
            
        return self

    def predict(self, X):
        n_samples = X.shape[0]
        n_targets = max(max(s) for s in self.subsets_) + 1
        Y_pred = np.zeros((n_samples, n_targets))
        counts = np.zeros(n_targets)
        
        for i, model in enumerate(self.models_):
            p = model.predict(X)
            if p.ndim == 1:
                p = p.reshape(-1, 1)
                
            subset = self.subsets_[i]
            Y_pred[:, subset] += p
            counts[subset] += 1
            
        counts[counts == 0] = 1
        return Y_pred / counts