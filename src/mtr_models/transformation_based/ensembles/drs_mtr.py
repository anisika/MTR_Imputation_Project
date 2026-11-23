import numpy as np
import gc
from sklearn.base import clone, BaseEstimator, RegressorMixin

class DRSMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_layers=2):
        self.base_estimator = base_estimator
        self.n_layers = n_layers
        self.layers_ = []

    def fit(self, X, Y):
        X_current = np.array(X, dtype=np.float32)
        Y_arr = np.array(Y, dtype=np.float32)
        
        if Y_arr.ndim == 1:
            Y_arr = Y_arr.reshape(-1, 1)
            
        n_samples, n_targets = Y_arr.shape
        self.layers_ = []
        
        for l in range(self.n_layers):
            layer_models = []
            Z = np.zeros((n_samples, n_targets), dtype=np.float32)
            
            for t in range(n_targets):
                model = clone(self.base_estimator)
                model.fit(X_current, Y_arr[:, t])
                Z[:, t] = model.predict(X_current)
                layer_models.append(model)
                
            self.layers_.append(layer_models)
            
            if l < self.n_layers - 1:
                X_new = np.hstack((X_current, Z))
                del X_current
                X_current = X_new
                
            del Z
            gc.collect()
            
        return self

    def predict(self, X):
        X_current = np.array(X, dtype=np.float32)
        n_samples = X_current.shape[0]
        n_targets = len(self.layers_[0])
        
        Z = np.zeros((n_samples, n_targets), dtype=np.float32)
        
        for l in range(self.n_layers):
            Z = np.zeros((n_samples, n_targets), dtype=np.float32)
            for t in range(n_targets):
                Z[:, t] = self.layers_[l][t].predict(X_current)
                
            if l < self.n_layers - 1:
                X_new = np.hstack((X_current, Z))
                del X_current
                X_current = X_new
                
        return Z