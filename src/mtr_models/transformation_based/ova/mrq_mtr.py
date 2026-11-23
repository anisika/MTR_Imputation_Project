import numpy as np
from sklearn.cluster import KMeans
from sklearn.base import clone, BaseEstimator, RegressorMixin

class MRQMTR(BaseEstimator, RegressorMixin):
    def __init__(self, classifier, n_clusters=50, random_state=42):
        self.classifier = classifier
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans_ = None
        self.clf_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n_samples = Y.shape[0]
        k = min(self.n_clusters, n_samples)
        self.kmeans_ = KMeans(n_clusters=k, random_state=self.random_state, n_init='auto')
        labels = self.kmeans_.fit_predict(Y)
        self.clf_ = clone(self.classifier).fit(X, labels)
        
        return self

    def predict(self, X):
        labels_pred = self.clf_.predict(X)
        return self.kmeans_.cluster_centers_[labels_pred]

