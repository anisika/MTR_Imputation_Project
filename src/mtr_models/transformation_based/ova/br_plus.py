import numpy as np
from sklearn.base import clone, BaseEstimator, RegressorMixin

class BRPlusRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator):
        self.base_estimator = base_estimator
        self.base_models_ = []
        self.extended_models_ = []
        self.n_targets_ = 0

    def fit(self, X, Y):
        X_arr = np.array(X)
        Y_arr = np.array(Y)
        self.n_targets_ = Y_arr.shape[1]
        
        self.base_models_ = []
        Z_train = np.zeros_like(Y_arr)
        
        for j in range(self.n_targets_):
            model = clone(self.base_estimator)
            model.fit(X_arr, Y_arr[:, j])
            self.base_models_.append(model)
            Z_train[:, j] = model.predict(X_arr)
            
        self.extended_models_ = []
        
        for j in range(self.n_targets_):
            Z_train_except_j = np.delete(Z_train, j, axis=1)
            X_aug = np.hstack((X_arr, Z_train_except_j))
            
            model_j = clone(self.base_estimator)
            model_j.fit(X_aug, Y_arr[:, j])
            self.extended_models_.append(model_j)
            
        return self

    def predict(self, X):
        X_arr = np.array(X)
        n_samples = X_arr.shape[0]
        
        Z_test = np.zeros((n_samples, self.n_targets_))
        for j in range(self.n_targets_):
            Z_test[:, j] = self.base_models_[j].predict(X_arr)
            
        Y_pred = np.zeros((n_samples, self.n_targets_))
        
        for j in range(self.n_targets_):
            Z_test_except_j = np.delete(Z_test, j, axis=1)
            X_aug = np.hstack((X_arr, Z_test_except_j))
            Y_pred[:, j] = self.extended_models_[j].predict(X_aug)
            
        return Y_pred