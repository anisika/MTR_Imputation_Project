import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class LacovaMTR(BaseEstimator, RegressorMixin):
    def __init__(self, min_samples_split=5, max_depth=5, random_state=42):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.random_state = random_state
        self.is_leaf_ = False
        self.split_type_ = None 
        self.br_models_ = None
        self.split_feature_ = None
        self.split_threshold_ = None
        self.left_child_ = None
        self.right_child_ = None
        self.leaf_prediction_ = None

    def _calc_threshold(self, Y):
        n_samples = Y.shape[0]
        if n_samples <= 1:
            return 0.0
            
        p = np.mean(Y, axis=0)
        p_clamped = np.clip(p, 1e-6, 1 - 1e-6)
        
        sum_mu = 0.0
        sum_var = 0.0
        n_targets = Y.shape[1]
        
        for j in range(n_targets):
            for k in range(j + 1, n_targets):
                term = p_clamped[j] * p_clamped[k] * (1 - p_clamped[j]) * (1 - p_clamped[k])
                sum_mu += np.sqrt(term)
                sum_var += term
                
        mu = np.sqrt(2 / ((n_samples - 1) * np.pi)) * sum_mu
        sigma2 = ((1 - 2 / np.pi) / (n_samples - 1)) * sum_var
        
        return mu + 2 * np.sqrt(sigma2)

    def fit(self, X, Y, depth=0):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n_samples, n_targets = Y.shape
        sum_var = np.sum(np.var(Y, axis=0))
        
        if sum_var < 1e-6 or n_samples < self.min_samples_split or (self.max_depth is not None and depth >= self.max_depth):
            self.is_leaf_ = True
            self.leaf_prediction_ = np.mean(Y, axis=0)
            return self

        cov_matrix = np.atleast_2d(np.cov(Y, rowvar=False)) if n_samples > 1 else np.zeros((n_targets, n_targets))
        sum_abs_cov = np.sum(np.abs(cov_matrix)) - np.trace(np.abs(cov_matrix))
        
        cov_threshold = self._calc_threshold(Y)

        if sum_abs_cov <= cov_threshold:
            self.is_leaf_ = False
            self.split_type_ = 'vertical'
            self.br_models_ = [DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state).fit(X, Y[:, i]) for i in range(n_targets)]
            return self

        best_q = np.inf
        best_feature = None
        best_threshold = None
        best_left_idx = None
        best_right_idx = None

        for f_idx in range(X.shape[1]):
            unique_vals = np.unique(X[:, f_idx])
            if len(unique_vals) > 15:
                thresholds = np.percentile(unique_vals, np.linspace(10, 90, 9))
            else:
                thresholds = [(unique_vals[i] + unique_vals[i+1]) / 2.0 for i in range(len(unique_vals) - 1)]
                
            for threshold in np.unique(thresholds):
                left_idx = X[:, f_idx] <= threshold
                right_idx = ~left_idx
                
                if np.sum(left_idx) == 0 or np.sum(right_idx) == 0:
                    continue
                    
                Y_left = Y[left_idx]
                Y_right = Y[right_idx]
                
                var_l = np.sum(np.var(Y_left, axis=0))
                var_r = np.sum(np.var(Y_right, axis=0))
                
                cov_l = np.atleast_2d(np.cov(Y_left, rowvar=False)) if len(Y_left) > 1 else np.zeros((n_targets, n_targets))
                cov_r = np.atleast_2d(np.cov(Y_right, rowvar=False)) if len(Y_right) > 1 else np.zeros((n_targets, n_targets))
                
                abs_cov_l = np.sum(np.abs(cov_l)) - np.trace(np.abs(cov_l))
                abs_cov_r = np.sum(np.abs(cov_r)) - np.trace(np.abs(cov_r))
                
                q_l = min(var_l, abs_cov_l)
                q_r = min(var_r, abs_cov_r)
                
                q_total = (len(Y_left) / n_samples) * q_l + (len(Y_right) / n_samples) * q_r
                
                if q_total < best_q:
                    best_q = q_total
                    best_feature = f_idx
                    best_threshold = threshold
                    best_left_idx = left_idx
                    best_right_idx = right_idx

        if best_feature is None:
            self.is_leaf_ = True
            self.leaf_prediction_ = np.mean(Y, axis=0)
            return self

        self.is_leaf_ = False
        self.split_type_ = 'horizontal'
        self.split_feature_ = best_feature
        self.split_threshold_ = best_threshold
        
        self.left_child_ = LacovaMTR(min_samples_split=self.min_samples_split, max_depth=self.max_depth, random_state=self.random_state)
        self.left_child_.fit(X[best_left_idx], Y[best_left_idx], depth + 1)
        
        self.right_child_ = LacovaMTR(min_samples_split=self.min_samples_split, max_depth=self.max_depth, random_state=self.random_state)
        self.right_child_.fit(X[best_right_idx], Y[best_right_idx], depth + 1)

        return self

    def predict(self, X):
        n_samples = X.shape[0]
        if self.is_leaf_:
            return np.tile(self.leaf_prediction_, (n_samples, 1))
            
        if self.split_type_ == 'vertical':
            preds = [model.predict(X).reshape(-1, 1) for model in self.br_models_]
            return np.hstack(preds)
            
        preds = np.zeros((n_samples, self.left_child_.predict(X[:1]).shape[1]))
        left_mask = X[:, self.split_feature_] <= self.split_threshold_
        right_mask = ~left_mask
        
        if np.any(left_mask):
            preds[left_mask] = self.left_child_.predict(X[left_mask])
        if np.any(right_mask):
            preds[right_mask] = self.right_child_.predict(X[right_mask])
            
        return preds