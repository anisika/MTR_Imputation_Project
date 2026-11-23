import numpy as np
import gc
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

class DSTARSMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, max_layers=2, epsilon=1e-4, phi=0.5, n_folds=2):
        self.base_estimator = base_estimator
        self.max_layers = max_layers
        self.epsilon = epsilon
        self.phi = phi
        self.n_folds = n_folds
        self.track_ = None
        self.models_ = []

    def fit(self, X, Y):
        X_arr = np.array(X, dtype=np.float32)
        Y_arr = np.array(Y, dtype=np.float32)
        n_samples, n_targets = Y_arr.shape
        
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        track_counts = np.zeros((self.max_layers, n_targets))
        
        for tr_idx, val_idx in kf.split(X_arr):
            X_tr, Y_tr = X_arr[tr_idx], Y_arr[tr_idx]
            X_val, Y_val = X_arr[val_idx], Y_arr[val_idx]
            
            T_tr = None
            T_val = None
            errors = np.full(n_targets, np.inf)
            
            for l in range(self.max_layers):
                T_tr_new = np.zeros((len(X_tr), n_targets), dtype=np.float32) if T_tr is None else T_tr.copy()
                T_val_new = np.zeros((len(X_val), n_targets), dtype=np.float32) if T_val is None else T_val.copy()
                
                input_tr = X_tr if T_tr is None else np.hstack((X_tr, T_tr))
                input_val = X_val if T_val is None else np.hstack((X_val, T_val))
                
                for t in range(n_targets):
                    model = clone(self.base_estimator)
                    model.fit(input_tr, Y_tr[:, t])
                    prd = model.predict(input_val)
                    rmse = np.sqrt(np.mean((Y_val[:, t] - prd)**2))
                    
                    if rmse + self.epsilon < errors[t]:
                        errors[t] = rmse
                        track_counts[l, t] += 1
                        T_tr_new[:, t] = model.predict(input_tr)
                        T_val_new[:, t] = prd
                    elif T_tr is None:
                        T_tr_new[:, t] = model.predict(input_tr)
                        T_val_new[:, t] = prd
                        
                    del model
                    
                del T_tr, T_val, input_tr, input_val
                T_tr = T_tr_new
                T_val = T_val_new
                gc.collect()
                
            del X_tr, Y_tr, X_val, Y_val, T_tr, T_val
            gc.collect()
                
        self.track_ = (track_counts / self.n_folds) >= self.phi
        
        self.models_ = []
        Y_approx = None
        
        for l in range(self.max_layers):
            layer_models = {}
            Y_aux = np.zeros((n_samples, n_targets), dtype=np.float32) if Y_approx is None else Y_approx.copy()
            input_X = X_arr if Y_approx is None else np.hstack((X_arr, Y_approx))
            
            for t in range(n_targets):
                if self.track_[l, t]:
                    model = clone(self.base_estimator)
                    model.fit(input_X, Y_arr[:, t])
                    Y_aux[:, t] = model.predict(input_X)
                    layer_models[t] = model
                    
            self.models_.append(layer_models)
            del Y_approx, input_X
            Y_approx = Y_aux
            gc.collect()
            
        return self

    def predict(self, X):
        X_arr = np.array(X, dtype=np.float32)
        n_samples = X_arr.shape[0]
        n_targets = self.track_.shape[1]
        
        Y_approx = None
        for l in range(self.max_layers):
            layer_models = self.models_[l]
            Y_aux = np.zeros((n_samples, n_targets), dtype=np.float32) if Y_approx is None else Y_approx.copy()
            input_X = X_arr if Y_approx is None else np.hstack((X_arr, Y_approx))
            
            for t in range(n_targets):
                if t in layer_models:
                    Y_aux[:, t] = layer_models[t].predict(input_X)
                    
            Y_approx = Y_aux
            
        return Y_approx