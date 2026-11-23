import numpy as np
from sklearn.multioutput import RegressorChain
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin

class MCRCRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_particles=5, random_state=42, n_jobs=-1):
        self.base_estimator = base_estimator
        self.n_particles = n_particles
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = None
        self.sigmas_ = None
        self.order_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        self.model = RegressorChain(self.base_estimator, order='random', random_state=self.random_state)
        self.model.fit(X, Y)
        self.order_ = self.model.order_

        self.sigmas_ = np.zeros(Y.shape[1])
        Y_pred_train = self.model.predict(X)
        for i, target_idx in enumerate(self.order_):
            self.sigmas_[i] = np.std(Y[:, target_idx] - Y_pred_train[:, target_idx]) + 1e-6

        return self

    def predict(self, X):
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]
        n_targets = len(self.order_)
        Y_pred_final = np.zeros((n_samples, n_targets))

        batch_size = 500

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            X_batch = X[start_idx:end_idx]
            n_batch = X_batch.shape[0]

            X_rep = np.repeat(X_batch, self.n_particles, axis=0)
            particles_Y = np.zeros((n_batch * self.n_particles, n_targets))
            log_weights = np.zeros(n_batch * self.n_particles)

            for i, estimator in enumerate(self.model.estimators_):
                target_idx = self.order_[i]

                mus = estimator.predict(X_rep)
                sigma = self.sigmas_[i]

                sampled_y = rng.normal(loc=mus, scale=sigma)
                particles_Y[:, target_idx] = sampled_y

                log_probs = norm.logpdf(sampled_y, loc=mus, scale=sigma)
                log_weights += log_probs

                X_rep = np.hstack((X_rep, sampled_y.reshape(-1, 1)))

            log_weights = log_weights.reshape(n_batch, self.n_particles)
            max_log_weights = np.max(log_weights, axis=1, keepdims=True)
            weights = np.exp(log_weights - max_log_weights)
            weights_sum = np.sum(weights, axis=1, keepdims=True)

            safe_mask = weights_sum.flatten() > 0
            weights[safe_mask] /= weights_sum[safe_mask]
            weights[~safe_mask] = 1.0 / self.n_particles

            particles_Y = particles_Y.reshape(n_batch, self.n_particles, n_targets)

            for i in range(n_batch):
                best_idx = np.argmax(weights[i])
                Y_pred_final[start_idx + i] = particles_Y[i, best_idx]

        return Y_pred_final


class PFRCRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_particles=5, eta=0.5, random_state=42, n_jobs=-1):
        self.base_estimator = base_estimator
        self.n_particles = n_particles
        self.eta = eta
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = None
        self.sigmas_ = None
        self.order_ = None

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)

        self.model = RegressorChain(self.base_estimator, order='random', random_state=self.random_state)
        self.model.fit(X, Y)
        self.order_ = self.model.order_

        self.sigmas_ = np.zeros(Y.shape[1])
        Y_pred_train = self.model.predict(X)
        for i, target_idx in enumerate(self.order_):
            self.sigmas_[i] = np.std(Y[:, target_idx] - Y_pred_train[:, target_idx]) + 1e-6

        return self

    def predict(self, X):
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]
        n_targets = len(self.order_)
        Y_pred_final = np.zeros((n_samples, n_targets))

        batch_size = 500

        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            X_batch = X[start_idx:end_idx]
            n_batch = X_batch.shape[0]

            X_rep = np.repeat(X_batch, self.n_particles, axis=0)
            particles_Y = np.zeros((n_batch, self.n_particles, n_targets))
            log_weights = np.zeros((n_batch, self.n_particles))

            for i, estimator in enumerate(self.model.estimators_):
                target_idx = self.order_[i]

                mus = estimator.predict(X_rep)
                sigma = self.sigmas_[i]

                sampled_y = rng.normal(loc=mus, scale=sigma)
                particles_Y[:, :, target_idx] = sampled_y.reshape(n_batch, self.n_particles)

                log_probs = norm.logpdf(sampled_y, loc=mus, scale=sigma).reshape(n_batch, self.n_particles)
                log_weights += log_probs

                max_log = np.max(log_weights, axis=1, keepdims=True)
                w = np.exp(log_weights - max_log)
                w_sum = np.sum(w, axis=1, keepdims=True)

                safe_mask = w_sum.flatten() > 0
                w[safe_mask] = w[safe_mask] / w_sum[safe_mask]
                w[~safe_mask] = 1.0 / self.n_particles

                ess = 1.0 / (np.sum(w ** 2, axis=1) + 1e-10)

                needs_resample = ess <= self.eta * self.n_particles
                resample_indices = np.where(needs_resample)[0]

                for idx in resample_indices:
                    p_weights = w[idx]
                    if np.sum(p_weights) == 0 or np.isnan(np.sum(p_weights)):
                        p_weights = np.ones(self.n_particles) / self.n_particles
                    else:
                        p_weights = p_weights / np.sum(p_weights)

                    chosen = rng.choice(self.n_particles, size=self.n_particles, p=p_weights, replace=True)

                    particles_Y[idx] = particles_Y[idx, chosen]

                    start = idx * self.n_particles
                    end = (idx + 1) * self.n_particles
                    X_rep[start:end] = X_rep[start:end][chosen]

                    log_weights[idx] = 0.0

                new_feature = particles_Y[:, :, target_idx].flatten().reshape(-1, 1)
                X_rep = np.hstack((X_rep, new_feature))

            max_log = np.max(log_weights, axis=1, keepdims=True)
            w = np.exp(log_weights - max_log)

            for i in range(n_batch):
                best_idx = np.argmax(w[i])
                Y_pred_final[start_idx + i] = particles_Y[i, best_idx]

        return Y_pred_final