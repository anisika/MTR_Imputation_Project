import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse

class FIREROSMTR:
    def __init__(self, n_estimators=100, max_depth=3, subset_size=0.25, alpha=1.0, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.subset_size = subset_size
        self.alpha = alpha
        self.random_state = random_state
        self.models_ = []
        self.subsets_ = []
        self.enc_ = None
        self.ridges_ = []
        self.avg_ = None

    def fit(self, X, Y):
        self.avg_ = np.mean(Y, axis=0)
        n_targets = Y.shape[1]
        k = max(1, int(n_targets * self.subset_size))
        rng = np.random.RandomState(self.random_state)
        
        self.models_ = []
        self.subsets_ = []
        
        for i in range(self.n_estimators):
            seed = self.random_state + i
            local_rng = np.random.RandomState(seed)
            subset = local_rng.choice(n_targets, size=k, replace=False)
            
            model = RandomForestRegressor(n_estimators=1, max_depth=self.max_depth, random_state=seed, bootstrap=False, n_jobs=1)
            model.fit(X, Y[:, subset])
            
            self.models_.append(model)
            self.subsets_.append(subset)
            
        leaves = np.column_stack([m.apply(X)[:, 0] for m in self.models_])
        self.enc_ = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
        X_rules = self.enc_.fit_transform(leaves)
        
        rule_to_target_mask = np.zeros((X_rules.shape[1], n_targets))
        offset = 0
        for i in range(self.n_estimators):
            n_cats = len(self.enc_.categories_[i])
            rule_to_target_mask[offset:offset+n_cats, self.subsets_[i]] = 1
            offset += n_cats
            
        self.ridges_ = []
        for t in range(n_targets):
            valid_rules = rule_to_target_mask[:, t] == 1
            if np.any(valid_rules):
                X_rules_subset = X_rules[:, valid_rules]
                ridge = Ridge(alpha=self.alpha)
                ridge.fit(X_rules_subset, Y[:, t] - self.avg_[t])
                self.ridges_.append((valid_rules, ridge))
            else:
                self.ridges_.append((None, None))
                
        return self

    def predict(self, X):
        leaves = np.column_stack([m.apply(X)[:, 0] for m in self.models_])
        X_rules = self.enc_.transform(leaves)
        Y_pred = np.zeros((X.shape[0], len(self.avg_)))
        
        for t in range(len(self.avg_)):
            valid_rules, ridge = self.ridges_[t]
            if ridge is not None:
                X_rules_subset = X_rules[:, valid_rules]
                Y_pred[:, t] = ridge.predict(X_rules_subset) + self.avg_[t]
            else:
                Y_pred[:, t] = self.avg_[t]
                
        return Y_pred