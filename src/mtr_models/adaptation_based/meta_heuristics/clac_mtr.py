import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge
from sklearn.multioutput import RegressorChain
from sklearn.base import BaseEstimator, RegressorMixin

class CLACMTR(BaseEstimator, RegressorMixin):
    def __init__(self, k=20, alpha=1.0, random_state=42, n_jobs=-1):
        self.k = k
        self.alpha = alpha
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.nn_ = NearestNeighbors(n_neighbors=self.k, n_jobs=self.n_jobs)
        self.X_train_ = None
        self.Y_train_ = None

    def fit(self, X, Y):
        self.X_train_ = np.array(X)
        self.Y_train_ = np.array(Y)
        self.nn_.fit(X)
        return self

    def predict(self, X):
        dist, ind = self.nn_.kneighbors(X)
        Y_pred = np.zeros((X.shape[0], self.Y_train_.shape[1]))
        
        for i in range(X.shape[0]):
            local_X = self.X_train_[ind[i]]
            local_Y = self.Y_train_[ind[i]]
            
            if np.var(local_Y) < 1e-6:
                Y_pred[i] = np.mean(local_Y, axis=0)
            else:
                base_reg = Ridge(alpha=self.alpha)
                chain = RegressorChain(base_estimator=base_reg, random_state=self.random_state)
                chain.fit(local_X, local_Y)
                Y_pred[i] = chain.predict(X[i].reshape(1, -1))[0]
                
        return Y_pred