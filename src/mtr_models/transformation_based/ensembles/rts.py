import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.multioutput import MultiOutputRegressor

class RandomTargetSubspaces(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_estimators=15, subset_size=3, random_state=42):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.subset_size = subset_size
        self.random_state = random_state
        self.models_ = []
        self.subspaces_ = []
        self.n_targets_ = 0

    def fit(self, X, Y):
        if not isinstance(Y, np.ndarray):
            Y = np.array(Y)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        rng = np.random.RandomState(self.random_state)
        n_samples, self.n_targets_ = Y.shape
        
        actual_subset_size = min(self.subset_size, self.n_targets_)
        
        self.models_ = []
        self.subspaces_ = []
        uncovered_targets = set(range(self.n_targets_))
        
        for i in range(self.n_estimators):
            if len(uncovered_targets) > 0:
                must_include = list(uncovered_targets)[:actual_subset_size]
                remaining_slots = actual_subset_size - len(must_include)
                
                if remaining_slots > 0:
                    available_pool = list(set(range(self.n_targets_)) - set(must_include))
                    random_addition = rng.choice(available_pool, remaining_slots, replace=False).tolist()
                    subspace = must_include + random_addition
                else:
                    subspace = must_include
                    
                for t in subspace:
                    uncovered_targets.discard(t)
            else:
                subspace = rng.choice(self.n_targets_, actual_subset_size, replace=False).tolist()
                
            subspace = np.array(subspace)
            self.subspaces_.append(subspace)
            
            base_model = clone(self.base_estimator)
            model = MultiOutputRegressor(base_model, n_jobs=1)
            model.fit(X, Y[:, subspace])
            self.models_.append(model)
            
        return self

    def predict(self, X):
        n_samples = X.shape[0]
        Y_pred_sum = np.zeros((n_samples, self.n_targets_))
        Y_pred_count = np.zeros(self.n_targets_)
        
        for model, subspace in zip(self.models_, self.subspaces_):
            preds = model.predict(X)
            
            if preds.ndim == 1:
                preds = preds.reshape(-1, 1)
                
            for idx, target_idx in enumerate(subspace):
                Y_pred_sum[:, target_idx] += preds[:, idx]
                Y_pred_count[target_idx] += 1
                
        Y_pred_count[Y_pred_count == 0] = 1 
        
        return Y_pred_sum / Y_pred_count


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