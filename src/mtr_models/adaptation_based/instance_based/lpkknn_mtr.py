import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.base import BaseEstimator, RegressorMixin

class LPkNNMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_clusters=10, k=5, random_state=42, n_jobs=-1):
        self.n_clusters = n_clusters
        self.k = k
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        self.classifier_ = KNeighborsClassifier(n_neighbors=self.k, n_jobs=self.n_jobs)
        self.cluster_regressors_ = {}

    def fit(self, X, Y):
        n_samples = X.shape[0]
        n_clusters = min(self.n_clusters, n_samples)
        self.kmeans_.set_params(n_clusters=n_clusters)
        
        cluster_labels = self.kmeans_.fit_predict(Y)
        self.classifier_.fit(X, cluster_labels)
        
        for c in range(n_clusters):
            mask = cluster_labels == c
            if np.sum(mask) > 0:
                reg = KNeighborsRegressor(n_neighbors=min(self.k, np.sum(mask)), n_jobs=self.n_jobs)
                reg.fit(X[mask], Y[mask])
                self.cluster_regressors_[c] = reg
        return self

    def predict(self, X):
        pred_clusters = self.classifier_.predict(X)
        Y_pred = np.zeros((X.shape[0], self.kmeans_.cluster_centers_.shape[1]))
        
        for c in np.unique(pred_clusters):
            mask = pred_clusters == c
            if c in self.cluster_regressors_:
                Y_pred[mask] = self.cluster_regressors_[c].predict(X[mask])
            else:
                Y_pred[mask] = self.kmeans_.cluster_centers_[c]
                
        return Y_pred