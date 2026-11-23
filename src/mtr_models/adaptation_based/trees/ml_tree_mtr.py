import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

class MLTreeMTR(BaseEstimator, RegressorMixin):
    def __init__(self, min_samples_split=5, max_depth=6, random_state=42, max_bins=10):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.random_state = random_state
        self.max_bins = max_bins
        self.is_leaf_ = False
        self.split_feature_ = None
        self.split_threshold_ = None
        self.left_child_ = None
        self.right_child_ = None
        self.leaf_prediction_ = None

    def fit(self, X, Y, depth=0):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n_samples, n_targets = Y.shape
        current_variance = np.sum(np.var(Y, axis=0))
        
        if current_variance < 1e-6 or n_samples < self.min_samples_split or (self.max_depth is not None and depth >= self.max_depth):
            self.is_leaf_ = True
            self.leaf_prediction_ = np.mean(Y, axis=0)
            return self

        best_variance_reduction = -1.0
        best_feature = None
        best_threshold = None
        best_left_idx = None
        best_right_idx = None

        for f_idx in range(X.shape[1]):
            X_f = X[:, f_idx]
            unique_vals = np.unique(X_f)
            
            if len(unique_vals) <= 1:
                continue
                
            if len(unique_vals) > self.max_bins:
                thresholds = np.percentile(unique_vals, np.linspace(100/self.max_bins, 100 - 100/self.max_bins, self.max_bins - 1))
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
                
            for threshold in np.unique(thresholds):
                left_idx = X_f <= threshold
                right_idx = ~left_idx
                
                if not np.any(left_idx) or not np.any(right_idx):
                    continue
                    
                Y_left = Y[left_idx]
                Y_right = Y[right_idx]
                
                var_l = np.sum(np.var(Y_left, axis=0))
                var_r = np.sum(np.var(Y_right, axis=0))
                
                weighted_variance = (len(Y_left) / n_samples) * var_l + (len(Y_right) / n_samples) * var_r
                reduction = current_variance - weighted_variance
                
                if reduction > best_variance_reduction:
                    best_variance_reduction = reduction
                    best_feature = f_idx
                    best_threshold = threshold
                    best_left_idx = left_idx
                    best_right_idx = right_idx

        if best_feature is None or best_variance_reduction <= 1e-6:
            self.is_leaf_ = True
            self.leaf_prediction_ = np.mean(Y, axis=0)
            return self

        self.is_leaf_ = False
        self.split_feature_ = best_feature
        self.split_threshold_ = best_threshold
        
        self.left_child_ = MLTreeMTR(
            min_samples_split=self.min_samples_split, max_depth=self.max_depth, 
            random_state=self.random_state, max_bins=self.max_bins
        )
        self.left_child_.fit(X[best_left_idx], Y[best_left_idx], depth + 1)
        
        self.right_child_ = MLTreeMTR(
            min_samples_split=self.min_samples_split, max_depth=self.max_depth, 
            random_state=self.random_state, max_bins=self.max_bins
        )
        self.right_child_.fit(X[best_right_idx], Y[best_right_idx], depth + 1)

        return self

    def predict(self, X):
        n_samples = X.shape[0]
        if self.is_leaf_:
            return np.tile(self.leaf_prediction_, (n_samples, 1))
            
        preds = np.zeros((n_samples, self.left_child_.predict(X[:1]).shape[1]))
        left_mask = X[:, self.split_feature_] <= self.split_threshold_
        right_mask = ~left_mask
        
        if np.any(left_mask):
            preds[left_mask] = self.left_child_.predict(X[left_mask])
        if np.any(right_mask):
            preds[right_mask] = self.right_child_.predict(X[right_mask])
            
        return preds