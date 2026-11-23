import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor

class SCMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_clusters=3, random_state=None):
        self.base_estimator = base_estimator
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans_ = None
        self.local_models_ = {}
        self.centroids_X_ = None
        self.scaler_ = None
        self.x_mean_ = None
        self.x_scale_ = None
        self.n_features_ = None
        self.n_targets_ = None
        self.global_model_ = None

    def fit(self, X, y):
        self.n_features_ = X.shape[1]
        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
        self.n_targets_ = y.shape[1]

        XY = np.hstack((X, y))
        self.scaler_ = StandardScaler()
        XY_scaled = self.scaler_.fit_transform(XY)

        self.x_mean_ = self.scaler_.mean_[:self.n_features_]
        self.x_scale_ = self.scaler_.scale_[:self.n_features_]
        self.x_scale_[self.x_scale_ == 0.0] = 1.0

        self.kmeans_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init='auto')
        cluster_labels = self.kmeans_.fit_predict(XY_scaled)

        self.centroids_X_ = self.kmeans_.cluster_centers_[:, :self.n_features_].copy()
        
        self.local_models_ = {}
        est = clone(self.base_estimator)
        try:
            self.global_model_ = est.fit(X, y)
        except ValueError:
            self.global_model_ = MultiOutputRegressor(est, n_jobs=1).fit(X, y)

        for k in range(self.n_clusters):
            indices = np.where(cluster_labels == k)[0]
            if len(indices) > 0:
                model = clone(self.base_estimator)
                try:
                    model.fit(X[indices], y[indices])
                except ValueError:
                    model = MultiOutputRegressor(model, n_jobs=1).fit(X[indices], y[indices])
                self.local_models_[k] = model
            else:
                self.centroids_X_[k] = np.inf
                self.local_models_[k] = None

        return self

    def predict(self, X):
        X_scaled = (X - self.x_mean_) / self.x_scale_

        X_sq = np.sum(X_scaled**2, axis=1, keepdims=True)
        C_sq = np.sum(self.centroids_X_**2, axis=1)
        dists = X_sq + C_sq - 2 * np.dot(X_scaled, self.centroids_X_.T)
        
        nearest_clusters = np.argmin(dists, axis=1)

        n_samples = X.shape[0]
        predictions = np.zeros((n_samples, self.n_targets_))

        for k in range(self.n_clusters):
            if self.local_models_[k] is not None:
                indices = np.where(nearest_clusters == k)[0]
                if len(indices) > 0:
                    preds = self.local_models_[k].predict(X[indices])
                    if preds.ndim == 1:
                        preds = preds.reshape(-1, 1)
                    predictions[indices] = preds

        return predictions