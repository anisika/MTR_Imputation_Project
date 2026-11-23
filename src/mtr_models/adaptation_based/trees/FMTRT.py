import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

class FMTRT(BaseEstimator, RegressorMixin):
    def __init__(self, max_depth=5, min_support=0.1):
        self.max_depth = max_depth
        self.min_support = min_support
        self.tree_ = None
        self.feature_mins_ = None
        self.feature_maxs_ = None
        self.n_targets_ = None

    def _fuzzify(self, X):
        X_norm = (X - self.feature_mins_) / (self.feature_maxs_ - self.feature_mins_ + 1e-8)
        X_norm = np.clip(X_norm, 0, 1)

        mu_low = np.maximum(0, 1 - 2 * X_norm)
        mu_mid = np.maximum(0, 1 - 2 * np.abs(X_norm - 0.5))
        mu_high = np.maximum(0, 2 * X_norm - 1)

        return np.stack([mu_low, mu_mid, mu_high], axis=-1)

    def fit(self, X, y):
        self.n_targets_ = y.shape[1] if len(y.shape) > 1 else 1
        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
            
        self.feature_mins_ = np.min(X, axis=0)
        self.feature_maxs_ = np.max(X, axis=0)

        fuzzy_X = self._fuzzify(X)
        n_samples = X.shape[0]
        initial_cg = np.ones(n_samples)

        fuzzy_X_flat = fuzzy_X.reshape(n_samples, -1)

        self.tree_ = self._build_node(fuzzy_X, fuzzy_X_flat, y, initial_cg, depth=0)
        return self

    def _build_node(self, fuzzy_X, fuzzy_X_flat, y, cg, depth):
        support = np.sum(cg)

        cg_y = cg[:, None] * y
        S_t = np.sum(cg_y, axis=0)
        parent_mean = S_t / (support + 1e-8)

        if depth >= self.max_depth or support < self.min_support * len(cg):
            return {'is_leaf': True, 'target_values': parent_mean}

        branch_support_flat = fuzzy_X_flat.T @ cg 
        branch_support = branch_support_flat.reshape(-1, 3)

        branch_sum_y_flat = fuzzy_X_flat.T @ cg_y
        branch_sum_y = branch_sum_y_flat.reshape(-1, 3, self.n_targets_)

        score_per_f = np.sum((branch_sum_y ** 2) / (branch_support[..., None] + 1e-8), axis=(1, 2))
        base_score = np.sum(S_t ** 2) / (support + 1e-8)
        var_reductions = score_per_f - base_score

        best_split_feat = np.argmax(var_reductions)
        best_var_reduction = var_reductions[best_split_feat]

        if best_var_reduction <= 1e-7:
            return {'is_leaf': True, 'target_values': parent_mean}

        node = {'is_leaf': False, 'split_feature': best_split_feat, 'branches': {}}

        for branch in range(3):
            branch_cg = cg * fuzzy_X[:, best_split_feat, branch]
            
            if np.sum(branch_cg) > 1e-8:
                node['branches'][branch] = self._build_node(
                    fuzzy_X, fuzzy_X_flat, y, branch_cg, depth + 1
                )
            else:

                node['branches'][branch] = {'is_leaf': True, 'target_values': parent_mean}

        return node

    def predict(self, X):
        fuzzy_X = self._fuzzify(X)
        n_samples = X.shape[0]
        
        predictions = np.zeros((n_samples, self.n_targets_))

        current_cg = np.ones((n_samples, 1))
        
        self._predict_all(fuzzy_X, self.tree_, current_cg, predictions)
        
        return predictions

    def _predict_all(self, fuzzy_X, node, current_cg, predictions):
        if node['is_leaf']:
            predictions += current_cg * node['target_values']
            return

        feat_idx = node['split_feature']
        for branch in range(3):
            branch_cg = current_cg * fuzzy_X[:, feat_idx, branch, np.newaxis]
            
            if np.any(branch_cg > 1e-8):
                self._predict_all(fuzzy_X, node['branches'][branch], branch_cg, predictions)