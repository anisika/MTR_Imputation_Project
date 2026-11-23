import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.multioutput import MultiOutputRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class TSFMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_clusters=5, n_jobs=-1):
        self.base_estimator = base_estimator
        self.n_clusters = n_clusters
        self.n_jobs = n_jobs
        self.base_model_ = None
        self.final_model_ = None
        self.cluster_centers_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        self.base_model_ = MultiOutputRegressor(self.base_estimator, n_jobs=self.n_jobs)
        self.base_model_.fit(X, Y)
        
        Y_pred_train = self.base_model_.predict(X)
        
        k = min(self.n_clusters, Y_pred_train.shape[0])
        clustering = AgglomerativeClustering(n_clusters=k)
        labels = clustering.fit_predict(Y_pred_train)
        
        self.cluster_centers_ = np.array([Y_pred_train[labels == c].mean(axis=0) for c in range(k)])
        
        distances = euclidean_distances(Y_pred_train, self.cluster_centers_)
        X_aug = np.hstack((X, distances))
        
        self.final_model_ = MultiOutputRegressor(self.base_estimator, n_jobs=self.n_jobs)
        self.final_model_.fit(X_aug, Y)
        
        return self

    def predict(self, X):
        Y_pred_base = self.base_model_.predict(X)
        distances = euclidean_distances(Y_pred_base, self.cluster_centers_)
        X_aug = np.hstack((X, distances))
        
        return self.final_model_.predict(X_aug)