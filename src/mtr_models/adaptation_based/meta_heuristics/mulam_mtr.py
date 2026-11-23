import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import RegressorChain
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error

class MuLAMMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_ants=10, iterations=20, alpha=1.0, decay=0.1, random_state=42):
        self.n_ants = n_ants
        self.iterations = iterations
        self.alpha = alpha
        self.decay = decay
        self.random_state = random_state
        self.best_order_ = None
        self.model_ = None

    def fit(self, X, Y):
        X_arr = np.array(X)
        Y_arr = np.array(Y)
        n_targets = Y_arr.shape[1]
        
        rng = np.random.RandomState(self.random_state)
        phero = np.ones((n_targets, n_targets))
        best_mse = np.inf
        best_path = None
        
        for _ in range(self.iterations):
            paths = []
            mses = []
            
            for _ in range(self.n_ants):
                path = [rng.randint(n_targets)]
                while len(path) < n_targets:
                    current = path[-1]
                    probs = phero[current, :].copy()
                    probs[path] = 0
                    sum_p = np.sum(probs)
                    
                    if sum_p == 0:
                        probs = np.ones(n_targets)
                        probs[path] = 0
                        probs /= np.sum(probs)
                    else:
                        probs /= sum_p
                        
                    next_node = rng.choice(n_targets, p=probs)
                    path.append(next_node)
                
                paths.append(path)
                
                chain = RegressorChain(
                    base_estimator=Ridge(alpha=self.alpha), 
                    order=path, 
                    random_state=self.random_state
                )
                chain.fit(X_arr, Y_arr)
                preds = chain.predict(X_arr)
                mse = mean_squared_error(Y_arr, preds)
                mses.append(mse)
                
                if mse < best_mse:
                    best_mse = mse
                    best_path = path.copy()
                    
            phero *= (1.0 - self.decay)
            
            for path, mse in zip(paths, mses):
                deposit = 1.0 / (mse + 1e-8)
                for i in range(len(path) - 1):
                    phero[path[i], path[i+1]] += deposit
                    
        self.best_order_ = best_path
        self.model_ = RegressorChain(
            base_estimator=Ridge(alpha=self.alpha), 
            order=self.best_order_, 
            random_state=self.random_state
        )
        self.model_.fit(X_arr, Y_arr)
        
        return self

    def predict(self, X):
        return self.model_.predict(np.array(X))