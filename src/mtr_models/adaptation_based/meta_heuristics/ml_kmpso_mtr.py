import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.base import BaseEstimator, RegressorMixin

class MLKMPSOMTR(BaseEstimator, RegressorMixin):
    def __init__(self, k=5, n_particles=10, iterations=20, w=0.729, c1=1.494, c2=1.494, random_state=42, n_jobs=-1):
        self.k = k
        self.n_particles = n_particles
        self.iterations = iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.best_weights_ = None
        self.X_train_ = None
        self.Y_train_ = None

    def fit(self, X, Y):
        self.X_train_ = np.array(X)
        self.Y_train_ = np.array(Y)
        n_samples, n_features = self.X_train_.shape
        
        rng = np.random.RandomState(self.random_state)
        particles = rng.rand(self.n_particles, n_features)
        particles /= np.sum(particles, axis=1, keepdims=True)
        velocities = np.zeros_like(particles)
        
        pbest = particles.copy()
        pbest_mse = np.full(self.n_particles, np.inf)
        gbest = None
        gbest_mse = np.inf
        
        nn = NearestNeighbors(n_neighbors=self.k + 1, n_jobs=self.n_jobs)
        
        for _ in range(self.iterations):
            for i in range(self.n_particles):
                X_weighted = self.X_train_ * np.sqrt(particles[i])
                nn.fit(X_weighted)
                _, ind = nn.kneighbors(X_weighted)
                
                preds = np.mean(self.Y_train_[ind[:, 1:]], axis=1)
                mse = np.mean((self.Y_train_ - preds) ** 2)
                
                if mse < pbest_mse[i]:
                    pbest_mse[i] = mse
                    pbest[i] = particles[i].copy()
                if mse < gbest_mse:
                    gbest_mse = mse
                    gbest = particles[i].copy()
                    
            r1 = rng.rand(self.n_particles, n_features)
            r2 = rng.rand(self.n_particles, n_features)
            
            velocities = (self.w * velocities + 
                          self.c1 * r1 * (pbest - particles) + 
                          self.c2 * r2 * (gbest - particles))
            
            particles += velocities
            particles = np.clip(particles, 0, 1)
            row_sums = np.sum(particles, axis=1, keepdims=True) + 1e-8
            particles /= row_sums
            
        self.best_weights_ = gbest
        return self

    def predict(self, X):
        X_arr = np.array(X)
        train_X_weighted = self.X_train_ * np.sqrt(self.best_weights_)
        test_X_weighted = X_arr * np.sqrt(self.best_weights_)
        
        nn = NearestNeighbors(n_neighbors=self.k, n_jobs=self.n_jobs)
        nn.fit(train_X_weighted)
        _, ind = nn.kneighbors(test_X_weighted)
        
        return np.mean(self.Y_train_[ind], axis=1)