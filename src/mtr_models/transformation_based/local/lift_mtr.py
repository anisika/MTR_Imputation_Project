import numpy as np
import gc
from sklearn.cluster import KMeans
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.metrics.pairwise import euclidean_distances

class LIFTMTR(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, r=0.1, n_jobs=-1, random_state=42):
        self.base_estimator = base_estimator
        self.r = r
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.models_ = []
        self.centers_ = []

    def fit(self, X, Y):
        X_arr = np.array(X, dtype=np.float32)
        Y_arr = np.array(Y, dtype=np.float32)

        if Y_arr.ndim == 1:
            Y_arr = Y_arr.reshape(-1, 1)

        n_samples, n_targets = Y_arr.shape
        self.models_ = []
        self.centers_ = []

        for k in range(n_targets):
            y_k = Y_arr[:, k]
            median_val = np.median(y_k)

            P_k = X_arr[y_k >= median_val]
            N_k = X_arr[y_k < median_val]

            m_k = max(1, int(self.r * min(len(P_k), len(N_k))))
            m_k = min(m_k, 50)

            kmeans_P = KMeans(n_clusters=m_k, random_state=self.random_state, n_init='auto')
            kmeans_N = KMeans(n_clusters=m_k, random_state=self.random_state, n_init='auto')

            if len(P_k) >= m_k:
                kmeans_P.fit(P_k)
                centers_P = kmeans_P.cluster_centers_
            else:
                centers_P = P_k

            if len(N_k) >= m_k:
                kmeans_N.fit(N_k)
                centers_N = kmeans_N.cluster_centers_
            else:
                centers_N = N_k

            centers = np.vstack((centers_P, centers_N)).astype(np.float32)

            Phi_X = euclidean_distances(X_arr, centers)
            Phi_X = np.array(Phi_X, dtype=np.float32)

            model = clone(self.base_estimator)
            model.fit(Phi_X, y_k)

            self.models_.append(model)
            self.centers_.append(centers)

            del P_k, N_k, kmeans_P, kmeans_N, centers_P, centers_N, Phi_X
            gc.collect()

        return self

    def predict(self, X):
        X_arr = np.array(X, dtype=np.float32)
        n_samples = X_arr.shape[0]
        n_targets = len(self.models_)
        
        Y_pred = np.zeros((n_samples, n_targets), dtype=np.float32)

        for k in range(n_targets):
            Phi_X = euclidean_distances(X_arr, self.centers_[k])
            Phi_X = np.array(Phi_X, dtype=np.float32)
            Y_pred[:, k] = self.models_[k].predict(Phi_X)
            
            del Phi_X
            gc.collect()

        return Y_pred