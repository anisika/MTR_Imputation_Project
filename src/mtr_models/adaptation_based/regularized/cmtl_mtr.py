import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

class CMTLMTR:
    def __init__(self, n_clusters=3, alpha=1.0, max_iter=10, random_state=42):
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.W_ = None
        self.kmeans_ = None

    def fit(self, X, Y):
        n_features = X.shape[1]
        n_targets = Y.shape[1]
        n_clusters = min(self.n_clusters, n_targets)
        
        self.W_ = np.linalg.lstsq(X, Y, rcond=None)[0]
        
        for _ in range(self.max_iter):
            self.kmeans_ = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init='auto')
            clusters = self.kmeans_.fit_predict(self.W_.T)
            
            for c in range(n_clusters):
                target_idx = np.where(clusters == c)[0]
                if len(target_idx) > 0:
                    Y_c = Y[:, target_idx]
                    reg = Ridge(alpha=self.alpha)
                    reg.fit(X, Y_c)
                    
                    self.W_[:, target_idx] = reg.coef_.reshape(len(target_idx), -1).T
                    
        return self

    def predict(self, X):
        return np.dot(X, self.W_)