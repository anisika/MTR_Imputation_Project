import numpy as np
from sklearn.multioutput import RegressorChain
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin

class mhsRCRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, order=None, n_iterations=15, random_state=42):
        self.base_estimator = base_estimator
        self.order = order
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.model = None
        self.sigmas_ = None
        self.order_ = None

    def fit(self, X, Y):
        self.model = RegressorChain(self.base_estimator, order=self.order, random_state=self.random_state)
        self.model.fit(X, Y)
        self.order_ = self.model.order_
        
        Y_pred_train = self.model.predict(X)
        self.sigmas_ = np.std(Y[:, self.order_] - Y_pred_train[:, self.order_], axis=0) + 1e-6
        return self

    def _log_pi(self, X, Y_eval):
        n_samples = X.shape[0]
        n_features = X.shape[1]
        n_targets = len(self.order_)
        
        log_probs = np.zeros(n_samples)
        X_aug = np.empty((n_samples, n_features + n_targets))
        X_aug[:, :n_features] = X
        
        for i, estimator in enumerate(self.model.estimators_):
            target_idx = self.order_[i]
            mu = estimator.predict(X_aug[:, :n_features + i])
            log_probs += norm.logpdf(Y_eval[:, target_idx], loc=mu, scale=self.sigmas_[i])
            X_aug[:, n_features + i] = Y_eval[:, target_idx]
            
        return log_probs

    def predict(self, X, Y_fixed=None, fixed_mask=None):
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]
        n_targets = len(self.order_)
        Y_pred_final = np.zeros((n_samples, n_targets))
        
        batch_size = 500
        
        base_preds = self.model.predict(X)
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            X_batch = X[start_idx:end_idx]
            n_batch = X_batch.shape[0]
            
            if Y_fixed is not None and fixed_mask is not None:
                Y_f_batch = Y_fixed[start_idx:end_idx]
                mask_batch = fixed_mask[start_idx:end_idx]
                Y_curr = np.where(mask_batch, Y_f_batch, base_preds[start_idx:end_idx] + rng.normal(0, 0.1, (n_batch, n_targets)))
            else:
                Y_curr = base_preds[start_idx:end_idx] + rng.normal(0, 0.1, (n_batch, n_targets))
                mask_batch = np.zeros_like(Y_curr, dtype=bool)

            log_pi_curr = self._log_pi(X_batch, Y_curr)

            for t in range(self.n_iterations):
                freeze_prob = (t / self.n_iterations) ** 2
                active_mask = (rng.rand(n_batch, n_targets) > freeze_prob) & (~mask_batch)
                
                noise = rng.normal(0, 0.1, size=(n_batch, n_targets))
                Y_prop = Y_curr.copy()
                Y_prop[active_mask] += noise[active_mask]
                
                log_pi_prop = self._log_pi(X_batch, Y_prop)

                log_alpha = log_pi_prop - log_pi_curr
                accept = np.log(rng.rand(n_batch) + 1e-10) < log_alpha

                Y_curr[accept] = Y_prop[accept]
                log_pi_curr[accept] = log_pi_prop[accept]
                
            Y_pred_final[start_idx:end_idx] = Y_curr

        return Y_pred_final


class mhsERCRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, n_chains=10, n_iterations=15, random_state=42):
        self.base_estimator = base_estimator
        self.n_chains = n_chains
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.chains = []

    def fit(self, X, Y):
        rng = np.random.RandomState(self.random_state)
        seeds = rng.randint(0, 100000, size=self.n_chains)
        self.chains = []
        
        for seed in seeds:
            model = mhsRCRegressor(
                base_estimator=self.base_estimator, 
                order='random', 
                n_iterations=self.n_iterations, 
                random_state=seed
            )
            model.fit(X, Y)
            self.chains.append(model)
            
        return self

    def predict(self, X, Y_fixed=None, fixed_mask=None):
        predictions = []
        for chain in self.chains:
            predictions.append(chain.predict(X, Y_fixed, fixed_mask))
            
        return np.mean(predictions, axis=0)