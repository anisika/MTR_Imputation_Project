import numpy as np
import gc
from sklearn.base import BaseEstimator, RegressorMixin
from src.mtr_models.adaptation_based.trees.ml_tree_mtr import MLTreeMTR

class MORFMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=15, max_depth=5, min_samples_split=5, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.trees_ = []
        self.feature_subsets_ = []
        self.n_targets_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.n_targets_ = Y.shape[1]
        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)
        
        n_sub_features = max(1, int(np.floor(np.log2(n_features) + 1)))
        
        self.trees_ = []
        self.feature_subsets_ = []
        
        for _ in range(self.n_estimators):
            bootstrap_indices = rng.randint(0, n_samples, size=n_samples)
            X_boot = X[bootstrap_indices]
            Y_boot = Y[bootstrap_indices]
            
            feature_indices = rng.choice(n_features, size=n_sub_features, replace=False)
            X_boot_sub = X_boot[:, feature_indices]
            
            tree = MLTreeMTR(
                min_samples_split=self.min_samples_split, 
                max_depth=self.max_depth, 
                random_state=rng.randint(np.iinfo(np.int32).max)
            )
            tree.fit(X_boot_sub, Y_boot)
            
            self.trees_.append(tree)
            self.feature_subsets_.append(feature_indices)
            
            del X_boot, Y_boot, X_boot_sub, bootstrap_indices
            gc.collect()
            
        return self

    def predict(self, X):
        n_samples = X.shape[0]
        n_targets = self.n_targets_
        
        ensemble_preds = np.zeros((n_samples, n_targets), dtype=np.float32)
        
        for tree, feature_indices in zip(self.trees_, self.feature_subsets_):
            X_sub = X[:, feature_indices]
            p = tree.predict(X_sub)
            if p.ndim == 1:
                p = p.reshape(-1, 1)
            ensemble_preds += p
            
            del X_sub, p
            gc.collect()
            
        return ensemble_preds / self.n_estimators