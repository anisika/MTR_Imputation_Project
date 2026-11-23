import numpy as np
from sklearn.tree import DecisionTreeRegressor

class PCRMTR:
    def __init__(self, max_rules=100, max_depth=3, random_state=42):
        self.max_rules = max_rules
        self.max_depth = max_depth
        self.random_state = random_state
        self.rules_ = []
        self.avg_ = None

    def fit(self, X, Y):
        X_rem = X
        Y_rem = Y
        self.avg_ = np.mean(Y, axis=0)
        
        for _ in range(self.max_rules):
            if X_rem.shape[0] < 5:
                break
                
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=self.random_state)
            tree.fit(X_rem, Y_rem)
            
            leaves = tree.apply(X_rem)
            unique_leaves, counts = np.unique(leaves, return_counts=True)
            
            best_leaf = unique_leaves[np.argmax(counts)]
            leaf_mask = leaves == best_leaf
            
            pred_val = np.mean(Y_rem[leaf_mask], axis=0)
            self.rules_.append((tree, best_leaf, pred_val))
            
            X_rem = X_rem[~leaf_mask]
            Y_rem = Y_rem[~leaf_mask]
            
        return self

    def predict(self, X):
        Y_pred = np.tile(self.avg_, (X.shape[0], 1))
        covered = np.zeros(X.shape[0], dtype=bool)
        
        for tree, leaf, val in self.rules_:
            leaves = tree.apply(X)
            mask = (leaves == leaf) & (~covered)
            if np.any(mask):
                Y_pred[mask] = val
                covered[mask] = True
                
        return Y_pred