import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import RegressorChain
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error

class GACCMTR(BaseEstimator, RegressorMixin):
    def __init__(self, pop_size=10, generations=20, alpha=1.0, random_state=42):
        self.pop_size = pop_size
        self.generations = generations
        self.alpha = alpha
        self.random_state = random_state
        self.best_order_ = None
        self.model_ = None

    def _evaluate(self, order, X_t, Y_t, X_v, Y_v):
        chain = RegressorChain(
            base_estimator=Ridge(alpha=self.alpha), 
            order=list(order), 
            random_state=self.random_state
        )
        chain.fit(X_t, Y_t)
        p_v = chain.predict(X_v)
        return mean_squared_error(Y_v, p_v)

    def fit(self, X, Y):
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
            
        n_targets = Y.shape[1]
        X_t, X_v, Y_t, Y_v = train_test_split(
            X, Y, test_size=0.2, random_state=self.random_state
        )
        
        np.random.seed(self.random_state)
        pop = [np.random.permutation(n_targets) for _ in range(self.pop_size)]
        
        for _ in range(self.generations):
            fitness = [self._evaluate(ind, X_t, Y_t, X_v, Y_v) for ind in pop]
            best_idx = np.argsort(fitness)[:self.pop_size//2]
            parents = [pop[i] for i in best_idx]
            next_gen = parents[:]
            
            while len(next_gen) < self.pop_size:
                p1 = parents[np.random.randint(len(parents))]
                p2 = parents[np.random.randint(len(parents))]
                
                if n_targets > 2:
                    cut = np.random.randint(1, n_targets - 1)
                    child = np.concatenate((p1[:cut], [x for x in p2 if x not in p1[:cut]]))
                else:
                    child = p1.copy()
                    
                if np.random.rand() < 0.1 and n_targets >= 2:
                    s1, s2 = np.random.choice(n_targets, 2, replace=False)
                    child[s1], child[s2] = child[s2], child[s1]
                    
                next_gen.append(child)
            pop = next_gen
            
        final_fitness = [self._evaluate(ind, X_t, Y_t, X_v, Y_v) for ind in pop]
        self.best_order_ = pop[np.argmin(final_fitness)]
        
        self.model_ = RegressorChain(
            base_estimator=Ridge(alpha=self.alpha), 
            order=list(self.best_order_), 
            random_state=self.random_state
        )
        self.model_.fit(X, Y)
        
        return self

    def predict(self, X):
        return self.model_.predict(X)