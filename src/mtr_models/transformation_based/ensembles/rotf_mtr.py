import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.decomposition import PCA
from sklearn.multioutput import MultiOutputRegressor

class RotFMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_estimators=100, k_features=3, n_jobs=-1, random_state=42):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.k_features = k_features
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.models_ = []
        self.rotations_ = []

    def fit(self, X, Y):
        n_features = X.shape[1]
        n_instances = X.shape[0]
        rng = np.random.RandomState(self.random_state)

        for i in range(self.n_estimators):
            features = rng.permutation(n_features)
            R = np.zeros((n_features, n_features))
            
            for j in range(0, n_features, self.k_features):
                subset = features[j:j+self.k_features]
                if len(subset) == 0: 
                    continue
                
                proj = rng.randn(Y.shape[1])
                y_proj = Y.dot(proj)
                
                n_select = rng.randint(max(1, int(0.1 * n_instances)), max(2, int(0.5 * n_instances) + 1))
                idx_select = np.argsort(y_proj)[:n_select]
                
                X_subset = X[idx_select][:, subset]
                
                idx_boot = rng.choice(n_select, size=max(1, int(0.5 * n_select)), replace=True)
                X_boot = X_subset[idx_boot]
                
                pca = PCA(random_state=rng)
                pca.fit(X_boot)
                components = pca.components_
                
                if components.shape[0] < len(subset):
                    comp_padded = np.eye(len(subset))
                    comp_padded[:components.shape[0], :] = components
                    components = comp_padded
                    
                R[np.ix_(subset, subset)] = components.T
                    
            X_rot = X.dot(R)
            est = clone(self.base_estimator)
            
            try:
                model = est.fit(X_rot, Y)
            except ValueError:
                model = MultiOutputRegressor(est, n_jobs=self.n_jobs).fit(X_rot, Y)
                
            self.models_.append(model)
            self.rotations_.append(R)

        return self

    def predict(self, X):
        preds = []
        for i in range(self.n_estimators):
            X_rot = X.dot(self.rotations_[i])
            preds.append(self.models_[i].predict(X_rot))
            
        return np.mean(preds, axis=0)