import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA 

class RRRMTR:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.ols = Ridge(alpha=1.0)
        self.pca = PCA(n_components=self.n_components) 
        self.B_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.ols.fit(X, Y)
        Y_hat = self.ols.predict(X)
        
        if Y_hat.ndim == 1:
            Y_hat = Y_hat.reshape(-1, 1)

        q = Y_hat.shape[1]
        
        if q < 2:
            self.B_ = self.ols.coef_.T
        else:
            self.pca.n_components = min(self.n_components, q - 1)
            self.pca.fit(Y_hat)
            self.B_ = self.ols.coef_.T @ self.pca.components_.T @ self.pca.components_
            
        return self

    def predict(self, X):
        return X @ self.B_ + self.ols.intercept_