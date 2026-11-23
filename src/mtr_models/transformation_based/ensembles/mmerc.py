import warnings
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.multioutput import RegressorChain
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

class CorrentropyFilterEstimator(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, s=0.5):
        self.base_estimator = base_estimator
        self.s = s

    def fit(self, X, y):
        n_samples = len(y)
        max_samples = 1500
        
        if n_samples > max_samples:
            idx_sub = np.random.choice(n_samples, max_samples, replace=False)
            X_sub = X[idx_sub]
            y_sub = y[idx_sub]
        else:
            X_sub = X
            y_sub = y
            
        model1 = clone(self.base_estimator)
        model1.fit(X_sub, y_sub)
        y_pred = model1.predict(X_sub)
        
        corr = 1 - np.exp(-(y_sub - y_pred)**2)
        
        n_select = max(1, int(self.s * len(y_sub)))
        if n_select < len(y_sub):
            idx_best = np.argpartition(corr, n_select - 1)[:n_select]
        else:
            idx_best = np.arange(len(y_sub))
            
        self.model2_ = clone(self.base_estimator)
        self.model2_.fit(X_sub[idx_best], y_sub[idx_best])
        return self

    def predict(self, X):
        return self.model2_.predict(X)

class mmERCRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_chains=5, s=0.5, random_state=42):
        self.base_estimator = base_estimator
        self.n_chains = n_chains
        self.s = s
        self.random_state = random_state
        self.chains = []

    def fit(self, X, Y):
        rng = np.random.RandomState(self.random_state)
        seeds = rng.randint(0, 100000, size=self.n_chains)
        
        self.chains = []
        for seed in seeds:
            filtered_estimator = CorrentropyFilterEstimator(self.base_estimator, s=self.s)
            chain = RegressorChain(filtered_estimator, order='random', random_state=seed)
            chain.fit(X, Y)
            self.chains.append(chain)
            
        return self

    def predict(self, X):
        all_preds = []
        for chain in self.chains:
            all_preds.append(chain.predict(X))
            
        all_preds = np.array(all_preds).transpose(1, 2, 0)
        
        n_instances, n_targets, n_chains = all_preds.shape
        final_preds = np.zeros((n_instances, n_targets))
        
        for i in range(n_instances):
            points = all_preds[i].T
            if np.all(points == points[0]):
                final_preds[i] = points[0]
            else:
                kmeans = KMeans(n_clusters=min(2, n_chains), n_init=1, random_state=self.random_state)
                labels = kmeans.fit_predict(points)
                counts = np.bincount(labels)
                largest_cluster = np.argmax(counts)
                final_preds[i] = np.mean(points[labels == largest_cluster], axis=0)
                
        return final_preds