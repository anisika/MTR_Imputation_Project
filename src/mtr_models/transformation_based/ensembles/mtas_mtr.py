import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

class MTASMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimators, meta_estimator, importance_threshold=0.01):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator
        self.importance_threshold = importance_threshold
        self.layer0_models_ = []
        self.layer1_models_ = []
        self.relevant_targets_ = {}

    def fit(self, X, Y):
        n_targets = Y.shape[1]
        n_base = len(self.base_estimators)
        
        self.relevant_targets_ = {}
        for j in range(n_targets):
            idx = [i for i in range(n_targets) if i != j]
            if not idx:
                self.relevant_targets_[j] = []
            else:
                rf = RandomForestRegressor(n_estimators=20, n_jobs=1, random_state=42)
                rf.fit(Y[:, idx], Y[:, j])
                rel = [idx[i] for i, imp in enumerate(rf.feature_importances_) if imp > self.importance_threshold]
                self.relevant_targets_[j] = rel
                
        self.layer0_models_ = []
        Z_all_list = []
        for est in self.base_estimators:
            model = MultiOutputRegressor(clone(est), n_jobs=1)
            model.fit(X, Y)
            self.layer0_models_.append(model)
            Z_all_list.append(model.predict(X))
            
        Z_all = np.hstack(Z_all_list)
        
        self.layer1_models_ = []
        for j in range(n_targets):
            rel = self.relevant_targets_[j]
            if rel:
                cols = [e * n_targets + k for e in range(n_base) for k in rel]
                X_aug = np.hstack((X, Z_all[:, cols]))
            else:
                X_aug = X
            
            meta_model = clone(self.meta_estimator)
            meta_model.fit(X_aug, Y[:, j])
            self.layer1_models_.append(meta_model)
            
        return self

    def predict(self, X):
        n_targets = len(self.layer1_models_)
        n_base = len(self.base_estimators)
        
        Z_all_list = [m.predict(X) for m in self.layer0_models_]
        Z_all = np.hstack(Z_all_list)
        
        Y_pred = np.zeros((X.shape[0], n_targets))
        
        for j in range(n_targets):
            rel = self.relevant_targets_[j]
            if rel:
                cols = [e * n_targets + k for e in range(n_base) for k in rel]
                X_aug = np.hstack((X, Z_all[:, cols]))
            else:
                X_aug = X
            Y_pred[:, j] = self.layer1_models_[j].predict(X_aug)
            
        return Y_pred