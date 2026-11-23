import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import Ridge

class IBLRMTR:
    def __init__(self, k=5, alpha=1.0):
        self.k = k
        self.alpha = alpha
        self.nn_ = NearestNeighbors(n_neighbors=self.k + 1)
        self.regressor_ = Ridge(alpha=self.alpha)
        self.Y_train_ = None

    def fit(self, X, Y):
        self.Y_train_ = np.array(Y)
        self.nn_.fit(X)
        distances, indices = self.nn_.kneighbors(X)
        
        Y_neighbors = np.zeros((X.shape[0], Y.shape[1]))
        for i in range(X.shape[0]):
            neighbor_idx = indices[i, 1:]
            Y_neighbors[i] = np.mean(self.Y_train_[neighbor_idx], axis=0)
            
        X_aug = np.hstack((X, Y_neighbors))
        self.regressor_.fit(X_aug, Y)
        return self

    def predict(self, X):
        distances, indices = self.nn_.kneighbors(X, n_neighbors=self.k)
        Y_neighbors = np.zeros((X.shape[0], self.Y_train_.shape[1]))
        
        for i in range(X.shape[0]):
            Y_neighbors[i] = np.mean(self.Y_train_[indices[i]], axis=0)
            
        X_aug = np.hstack((X, Y_neighbors))
        return self.regressor_.predict(X_aug)