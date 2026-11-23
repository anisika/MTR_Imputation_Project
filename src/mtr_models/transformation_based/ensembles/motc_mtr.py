import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import csr_matrix

class MOTCMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator):
        self.base_estimator = base_estimator
        self.models_ = {}
        self.tree_order_ = []
        self.children_map_ = {}
        self.n_targets_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.n_targets_ = Y.shape[1]
        corr = np.atleast_2d(np.abs(np.corrcoef(Y, rowvar=False)))
        np.fill_diagonal(corr, 0)
        
        dist = 1.0 - corr
        mst = minimum_spanning_tree(csr_matrix(dist)).toarray()
        mst = mst + mst.T
        
        adj_list = {i: [] for i in range(self.n_targets_)}
        for i in range(self.n_targets_):
            for j in range(i + 1, self.n_targets_):
                if mst[i, j] > 0:
                    adj_list[i].append(j)
                    adj_list[j].append(i)
                    
        root = np.argmax([len(adj_list[i]) for i in range(self.n_targets_)])
        visited = set()
        self.children_map_ = {i: [] for i in range(self.n_targets_)}
        self.tree_order_ = []
        
        def dfs(node):
            visited.add(node)
            for neighbor in adj_list[node]:
                if neighbor not in visited:
                    self.children_map_[node].append(neighbor)
                    dfs(neighbor)
            self.tree_order_.append(node)
            
        dfs(root)
        
        for i in range(self.n_targets_):
            if i not in visited:
                dfs(i)
                
        Z_train = np.zeros_like(Y, dtype=float)
        for node in self.tree_order_:
            if self.children_map_[node]:
                children_preds = Z_train[:, self.children_map_[node]]
                X_aug = np.hstack((X, children_preds))
            else:
                X_aug = X
                
            model = clone(self.base_estimator).fit(X_aug, Y[:, node])
            self.models_[node] = model
            Z_train[:, node] = model.predict(X_aug)
            
        return self

    def predict(self, X):
        Y_pred = np.zeros((X.shape[0], self.n_targets_))
        for node in self.tree_order_:
            if self.children_map_[node]:
                children_preds = Y_pred[:, self.children_map_[node]]
                X_aug = np.hstack((X, children_preds))
            else:
                X_aug = X
                
            Y_pred[:, node] = self.models_[node].predict(X_aug)
            
        return Y_pred