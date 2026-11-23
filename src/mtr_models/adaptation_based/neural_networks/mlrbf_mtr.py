import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel, euclidean_distances
from sklearn.linear_model import Ridge

class MLRBFRegressor:
    def __init__(self, n_centers=100, mu=1.0, alpha=1.0, random_state=42):
        self.n_centers = n_centers
        self.mu = mu
        self.alpha = alpha
        self.random_state = random_state
        self.kmeans_ = None
        self.ridge_ = None
        self.gamma_ = None

    def fit(self, X, Y):
        n_samples = X.shape[0]
        n_clusters = min(self.n_centers, n_samples)
        
        self.kmeans_ = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init='auto')
        self.kmeans_.fit(X)
        
        centers = self.kmeans_.cluster_centers_
        if n_clusters > 1:
            dists = euclidean_distances(centers, centers)
            avg_dist = np.sum(dists) / (n_clusters * (n_clusters - 1))
            sigma = self.mu * avg_dist
        else:
            sigma = self.mu
            
        sigma = max(sigma, 1e-8)
        self.gamma_ = 1.0 / (2 * sigma ** 2)
        
        H = rbf_kernel(X, centers, gamma=self.gamma_)
        
        self.ridge_ = Ridge(alpha=self.alpha)
        self.ridge_.fit(H, Y)
        
        return self

    def predict(self, X):
        H = rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma_)
        return self.ridge_.predict(H)