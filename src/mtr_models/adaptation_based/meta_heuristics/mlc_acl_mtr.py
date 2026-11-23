import numpy as np
from sklearn.linear_model import Ridge
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error

class MLCACLMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_ants=10, iterations=20, evaporation_rate=0.1, alpha=1.0, random_state=42):
        self.n_ants = n_ants
        self.iterations = iterations
        self.evaporation_rate = evaporation_rate
        self.alpha = alpha
        self.random_state = random_state
        self.best_mask_ = None
        self.model_ = None

    def fit(self, X, Y):
        X_arr = np.array(X)
        Y_arr = np.array(Y)
        n_features = X_arr.shape[1]
        
        rng = np.random.RandomState(self.random_state)
        pheromones = np.ones(n_features)
        
        best_global_mask = None
        best_global_mse = np.inf
        
        for _ in range(self.iterations):
            ant_masks = []
            ant_mses = []
            
            probs = pheromones / np.sum(pheromones)
            
            for _ in range(self.n_ants):
                mask = rng.rand(n_features) < np.clip(probs * n_features * 0.5, 0.1, 0.9)
                if not np.any(mask):
                    mask[rng.randint(0, n_features)] = True
                    
                X_masked = X_arr[:, mask]
                model = Ridge(alpha=self.alpha)
                model.fit(X_masked, Y_arr)
                preds = model.predict(X_masked)
                mse = mean_squared_error(Y_arr, preds)
                
                ant_masks.append(mask)
                ant_mses.append(mse)
                
                if mse < best_global_mse:
                    best_global_mse = mse
                    best_global_mask = mask.copy()
                    
            pheromones *= (1.0 - self.evaporation_rate)
            
            best_iteration_idx = np.argmin(ant_mses)
            best_iteration_mask = ant_masks[best_iteration_idx]
            best_iteration_mse = ant_mses[best_iteration_idx]
            
            deposit = 1.0 / (best_iteration_mse + 1e-8)
            pheromones[best_iteration_mask] += deposit
            
        self.best_mask_ = best_global_mask
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(X_arr[:, self.best_mask_], Y_arr)
        
        return self

    def predict(self, X):
        X_arr = np.array(X)
        return self.model_.predict(X_arr[:, self.best_mask_])