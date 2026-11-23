import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge

class SLEECImputer:
    def __init__(self, n_clusters=5, n_components=10, alpha=1.0, random_state=42):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.alpha = alpha
        self.random_state = random_state
        self.kmeans_ = None
        self.svds_ = {}
        self.regressors_ = {}

    def fit(self, X, Y=None):
        if Y is None:
            Y = np.copy(X)
            
        X_filled = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
        X_filled = np.nan_to_num(X_filled, nan=0.0)
        
        n_samples = X_filled.shape[0]
        n_clusters = min(self.n_clusters, n_samples)
        
        self.kmeans_ = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init='auto')
        labels = self.kmeans_.fit_predict(X_filled)
        
        Y_filled = np.where(np.isnan(Y), np.nanmean(Y, axis=0), Y)
        Y_filled = np.nan_to_num(Y_filled, nan=0.0)
        
        for c in range(n_clusters):
            mask = labels == c
            if np.sum(mask) < 2:
                continue
                
            X_c = X_filled[mask]
            Y_c = Y_filled[mask]
            
            k = min(self.n_components, Y_c.shape[1], X_c.shape[0] - 1)
            if k < 1:
                continue
                
            svd = TruncatedSVD(n_components=k, random_state=self.random_state)
            Y_proj = svd.fit_transform(Y_c)
            
            reg = Ridge(alpha=self.alpha)
            reg.fit(X_c, Y_proj)
            
            self.svds_[c] = svd
            self.regressors_[c] = reg
            
        return self

    def predict(self, X):
        X_filled = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
        X_filled = np.nan_to_num(X_filled, nan=0.0)
        
        labels = self.kmeans_.predict(X_filled)
        
        if not self.svds_:
            return X_filled
            
        first_c = list(self.svds_.keys())[0]
        Y_pred = np.zeros((X.shape[0], self.svds_[first_c].components_.shape[1]))
        
        for c in np.unique(labels):
            if c in self.regressors_:
                mask = labels == c
                Y_proj_pred = self.regressors_[c].predict(X_filled[mask])
                
                if Y_proj_pred.ndim == 1:
                    Y_proj_pred = Y_proj_pred.reshape(-1, 1)
                    
                Y_pred[mask] = self.svds_[c].inverse_transform(Y_proj_pred)
                
        return Y_pred

    def transform(self, X):
        preds = self.predict(X)
        X_imp = X.copy()
        mask = np.isnan(X)
        
        if preds.shape == X_imp.shape:
            X_imp[mask] = preds[mask]
            
        return X_imp