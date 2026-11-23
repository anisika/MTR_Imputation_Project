import numpy as np
from sklearn.linear_model import Ridge
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, RegressorMixin

class TNBCCMTR(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.chain_order_ = []
        self.parents_ = {}
        self.models_ = {}

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n_targets = Y.shape[1]
        
        corr = np.atleast_2d(np.corrcoef(Y, rowvar=False))
        dist = 1.0 - np.abs(corr)
        np.fill_diagonal(dist, 0)
        
        mst = minimum_spanning_tree(csr_matrix(dist)).toarray()
        mst_sym = mst + mst.T
        
        visited = set()
        order = []
        parents = {}
        
        def dfs(node, parent):
            visited.add(node)
            order.append(node)
            parents[node] = parent
            for neighbor in range(n_targets):
                if mst_sym[node, neighbor] > 0 and neighbor not in visited:
                    dfs(neighbor, node)
                    
        dfs(0, None)
        for i in range(n_targets):
            if i not in visited:
                dfs(i, None)
                
        self.chain_order_ = order
        self.parents_ = parents
        
        for node in self.chain_order_:
            parent = self.parents_[node]
            if parent is None:
                X_train = X
            else:
                X_train = np.hstack((X, Y[:, parent].reshape(-1, 1)))
                
            model = Ridge(alpha=self.alpha)
            model.fit(X_train, Y[:, node])
            self.models_[node] = model
            
        return self

    def predict(self, X):
        n_samples = X.shape[0]
        n_targets = len(self.chain_order_)
        Y_pred = np.zeros((n_samples, n_targets))
        
        for node in self.chain_order_:
            parent = self.parents_[node]
            if parent is None:
                X_test = X
            else:
                X_test = np.hstack((X, Y_pred[:, parent].reshape(-1, 1)))
                
            Y_pred[:, node] = self.models_[node].predict(X_test)
            
        return Y_pred