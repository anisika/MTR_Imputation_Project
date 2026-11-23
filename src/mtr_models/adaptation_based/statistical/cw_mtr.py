import numpy as np
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import CCA

class CWMTR:
    def __init__(self):
        self.ols = Ridge(alpha=1.0)
        self.cca = CCA(n_components=None)
        self.shrinkage_matrix = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.ols.fit(X, Y)
        Y_hat = self.ols.predict(X)
        
        if Y_hat.ndim == 1:
            Y_hat = Y_hat.reshape(-1, 1)
            
        n, p = X.shape
        q = Y.shape[1]
        
        try:
            self.cca.n_components = min(p, q)
            self.cca.fit(Y_hat, Y)
            
            U, V = self.cca.transform(Y_hat, Y)
            
            cc = np.array([np.corrcoef(U[:, i], V[:, i])[0, 1] for i in range(self.cca.n_components)])
            cc = np.clip(cc, 1e-6, 0.9999)
            
            shrinkage = np.maximum(0, 1 - ((1 - cc**2) * (n - p)) / (cc**2 * p + 1e-6))
            shrinkage = np.clip(shrinkage, 0, 1)
            
            T = self.cca.y_loadings_
            T_inv = np.linalg.pinv(T)
            
            D = np.diag(shrinkage)
            self.shrinkage_matrix = T @ D @ T_inv
        except Exception:
            self.shrinkage_matrix = np.eye(q)
            
        return self

    def predict(self, X):
        Y_hat = self.ols.predict(X)
        if Y_hat.ndim == 1:
            Y_hat = Y_hat.reshape(-1, 1)
        
        preds = Y_hat @ self.shrinkage_matrix
        return preds