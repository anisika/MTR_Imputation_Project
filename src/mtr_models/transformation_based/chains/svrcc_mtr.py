import numpy as np
from sklearn.svm import SVR
from sklearn.base import BaseEstimator, RegressorMixin 


class SVRCCMTR(BaseEstimator, RegressorMixin):
    def __init__(self, C=1.0, epsilon=0.1, gamma='scale'):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.models_ = []
        self.chain_ = []

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        Y_clean = np.nan_to_num(Y, nan=0.0)
        

        corr_matrix = np.atleast_2d(np.corrcoef(Y_clean, rowvar=False))
        np.fill_diagonal(corr_matrix, 0)
        
        sums = np.sum(np.abs(corr_matrix), axis=1)
        self.chain_ = list(np.argsort(sums)[::-1])

        self.models_ = []
        
        X_curr = X
        for target_idx in self.chain_:
            y_curr = Y_clean[:, target_idx]
            model = SVR(C=self.C, epsilon=self.epsilon, gamma=self.gamma)
            model.fit(X_curr, y_curr)
            self.models_.append(model)
            X_curr = np.hstack((X_curr, y_curr.reshape(-1, 1)))
            
        return self

    def predict(self, X):
        n_samples = X.shape[0]
        n_targets = len(self.chain_)
        Y_pred_raw = np.zeros((n_samples, n_targets))
        
        X_curr = X
        for idx, target_idx in enumerate(self.chain_):
            pred = self.models_[idx].predict(X_curr)
            Y_pred_raw[:, target_idx] = pred
            X_curr = np.hstack((X_curr, pred.reshape(-1, 1)))
            
        return Y_pred_raw