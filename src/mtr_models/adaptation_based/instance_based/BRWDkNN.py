import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import pairwise_distances

class BRWDkNN(BaseEstimator, RegressorMixin):
    def __init__(self, n_neighbors=5, learning_rate=0.01, epochs=50):
        self.n_neighbors = n_neighbors
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights_ = None
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        self.X_train_ = np.copy(X)
        self.y_train_ = np.copy(y)
        
        n_samples, n_targets = self.y_train_.shape
        self.weights_ = np.ones((n_samples, n_targets))

        dist_matrix = pairwise_distances(self.X_train_, self.X_train_)
        np.fill_diagonal(dist_matrix, np.inf)

        idx_i = np.arange(n_samples)[:, np.newaxis]

        for t in range(n_targets):
            w_t = self.weights_[:, t]
            y_t = self.y_train_[:, t]

            for epoch in range(self.epochs):
                wd_matrix = dist_matrix / w_t
                
                nn_indices = np.argpartition(wd_matrix, self.n_neighbors - 1, axis=1)[:, :self.n_neighbors]
                
                y_pred = np.mean(y_t[nn_indices], axis=1)
                error = y_pred - y_t
                
                nn_dists = dist_matrix[idx_i, nn_indices]
                nn_weights = w_t[nn_indices]
                
                grad_contributions = (error[:, np.newaxis] / self.n_neighbors) * (nn_dists / (nn_weights ** 2))
                
                gradient = np.zeros(n_samples)
                np.add.at(gradient, nn_indices.flatten(), grad_contributions.flatten())
                
                w_t -= self.learning_rate * gradient
                np.clip(w_t, 1e-5, None, out=w_t)

            self.weights_[:, t] = w_t
            
        return self

    def predict(self, X):
        n_samples_test = X.shape[0]
        n_targets = self.y_train_.shape[1]
        predictions = np.zeros((n_samples_test, n_targets))

        test_dist_matrix = pairwise_distances(X, self.X_train_)

        for t in range(n_targets):
            w_t = self.weights_[:, t]
            
            wd_matrix = test_dist_matrix / w_t
            
            nn_indices = np.argpartition(wd_matrix, self.n_neighbors - 1, axis=1)[:, :self.n_neighbors]
            
            y_t = self.y_train_[:, t]
            predictions[:, t] = np.mean(y_t[nn_indices], axis=1)

        return predictions