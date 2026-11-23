import numpy as np
from sklearn.linear_model import Ridge
from sklearn.covariance import GraphicalLasso

class CMLMTR:
    def __init__(self, alpha=1.0, gl_alpha=0.1, n_iter=5, lr=0.1):
        self.alpha = alpha
        self.gl_alpha = gl_alpha
        self.n_iter = n_iter
        self.lr = lr
        self.base_model_ = Ridge(alpha=self.alpha)
        self.precision_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.base_model_.fit(X, Y)
        Y_pred = self.base_model_.predict(X)
        if Y_pred.ndim == 1:
            Y_pred = Y_pred.reshape(-1, 1)
            
        residuals = Y - Y_pred
        residuals = np.asarray(residuals, dtype=np.float64)
        
        if residuals.shape[1] < 2:
            self.precision_ = np.array([[0.0]])
        else:
            gl = GraphicalLasso(alpha=self.gl_alpha, assume_centered=True)
            try:
                gl.fit(residuals)
                self.precision_ = gl.precision_
            except Exception:
                self.precision_ = np.eye(residuals.shape[1])
                
            self.precision_ = np.atleast_2d(self.precision_)
            np.fill_diagonal(self.precision_, 0)
            
        return self

    def predict(self, X):
        Y_base = self.base_model_.predict(X)
        if Y_base.ndim == 1:
            Y_base = Y_base.reshape(-1, 1)
            
        Y_pred = Y_base.copy()
        for _ in range(self.n_iter):
            adjustment = np.dot(Y_pred, self.precision_)
            Y_pred = Y_base - self.lr * adjustment
            
        return Y_pred