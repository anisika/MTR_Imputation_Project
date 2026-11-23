import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin

class MOBMTR(BaseEstimator, RegressorMixin):
    def __init__(self, max_depth=4, min_samples_leaf=15, alpha=1.0, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.alpha = alpha
        self.random_state = random_state

        self.tree_ = DecisionTreeRegressor(
            max_depth=self.max_depth, 
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state
        )
        self.leaf_models_ = {}
        self.fallback_model_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.fallback_model_ = Ridge(alpha=self.alpha).fit(X, Y)
        
        self.tree_.fit(X, Y)
        
        leaves = self.tree_.apply(X)
        unique_leaves = np.unique(leaves)
        
        for leaf in unique_leaves:
            mask = (leaves == leaf)
            X_leaf = X[mask]
            Y_leaf = Y[mask]
            
            local_model = Ridge(alpha=self.alpha)
            local_model.fit(X_leaf, Y_leaf)
            self.leaf_models_[leaf] = local_model
            
        return self

    def predict(self, X):
        leaves = self.tree_.apply(X)
        
        dummy_pred = self.fallback_model_.predict(X[0:1])
        if dummy_pred.ndim == 1:
            dummy_pred = dummy_pred.reshape(-1, 1)
            
        Y_pred = np.zeros((X.shape[0], dummy_pred.shape[1]))
        
        unique_leaves_in_test = np.unique(leaves)
        
        for leaf in unique_leaves_in_test:
            mask = (leaves == leaf)
            if leaf in self.leaf_models_:
                p = self.leaf_models_[leaf].predict(X[mask])
            else:
                p = self.fallback_model_.predict(X[mask])
                
            if p.ndim == 1:
                p = p.reshape(-1, 1)
                
            Y_pred[mask] = p
            
        return Y_pred