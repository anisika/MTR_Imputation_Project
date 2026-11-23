import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm

class pARFImputer:
    def __init__(self, n_estimators=20, corruption_rate=0.2, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.corruption_rate = corruption_rate
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)
        self.col_means_ = None

    def fit(self, X, y=None):
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        
        mask_complete = ~np.isnan(X).any(axis=1)
        X_c = X[mask_complete]
        
        if len(X_c) == 0:
            X_c = np.where(np.isnan(X), self.col_means_, X)
            
        rng = np.random.RandomState(self.random_state)
        corrupt_mask = rng.rand(*X_c.shape) < self.corruption_rate
        X_corrupted = X_c.copy()
        X_corrupted[corrupt_mask] = np.nan
        
        inds = np.where(np.isnan(X_corrupted))
        X_corrupted[inds] = np.take(self.col_means_, inds[1])
        
        if X_c.ndim == 2 and X_c.shape[1] == 1:
            X_c = np.ravel(X_c)
            
        self.model.fit(X_corrupted, X_c)
        return self

    def transform(self, X):
        X_fill = np.where(np.isnan(X), self.col_means_, X)
        preds = self.model.predict(X_fill)
        
        if preds.ndim == 1 and X.shape[1] > 1:
            preds = preds.reshape(-1, 1)
            
        return np.where(np.isnan(X), preds, X)

class itARFImputer:
    def __init__(self, n_estimators=20, max_iter=10, tol=1e-3, corruption_rate=0.2, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.tol = tol
        self.corruption_rate = corruption_rate
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)
        self.col_means_ = None

    def fit(self, X, y=None):
        rng = np.random.RandomState(self.random_state)
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        missing_mask = np.isnan(X)
        
        for _ in range(self.max_iter):
            X_old = X_filled.copy()
            corrupt_mask = rng.rand(*X_filled.shape) < self.corruption_rate
            X_corrupted = X_filled.copy()
            X_corrupted[corrupt_mask] = np.nan
            
            c_inds = np.where(np.isnan(X_corrupted))
            X_corrupted[c_inds] = np.take(self.col_means_, c_inds[1])
            
            Y_train = X_filled.copy()
            if Y_train.ndim == 2 and Y_train.shape[1] == 1:
                Y_train = np.ravel(Y_train)
                
            self.model.fit(X_corrupted, Y_train)
            preds = self.model.predict(X_filled)
            
            if preds.ndim == 1 and X_filled.shape[1] > 1:
                preds = preds.reshape(-1, 1)
                
            X_filled = np.where(missing_mask, preds, X)
            
            diff = np.linalg.norm(X_filled[missing_mask] - X_old[missing_mask]) / (np.linalg.norm(X_old[missing_mask]) + 1e-8)
            if diff < self.tol:
                break
        return self

    def transform(self, X):
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        missing_mask = np.isnan(X)
        
        for _ in range(self.max_iter):
            preds = self.model.predict(X_filled)
            if preds.ndim == 1 and X_filled.shape[1] > 1:
                preds = preds.reshape(-1, 1)
            X_filled = np.where(missing_mask, preds, X)
            
        return X_filled



class ditARFImputer:
    def __init__(self, n_estimators=20, max_iter=10, tol=1e-3, corruption_rate=0.2, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.tol = tol
        self.corruption_rate = corruption_rate
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)
        self.col_means_ = None

    def _calculate_weights(self, preds_list):
        preds_arr = np.array(preds_list)
        means = np.mean(preds_arr, axis=0)
        stds = np.std(preds_arr, axis=0) + 1e-6
        log_pdf = norm.logpdf(means, loc=means, scale=stds)
        
        if log_pdf.ndim > 1:
            log_weights = np.sum(log_pdf, axis=1)
        else:
            log_weights = log_pdf
            
        max_log = np.max(log_weights)
        if np.isnan(max_log) or np.isinf(max_log):
            max_log = 0.0
            
        weights = np.exp(log_weights - max_log)
        weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=0.0)
        
        w_sum = np.sum(weights)
        if w_sum == 0 or np.isnan(w_sum):
            weights = np.ones_like(weights) / len(weights)
        else:
            weights = weights / w_sum
            
        return weights

    def fit(self, X, y=None):
        rng = np.random.RandomState(self.random_state)
        
        with np.errstate(all='ignore'):
            self.col_means_ = np.nanmean(X, axis=0)
            
        global_mean = np.nanmean(X)
        if np.isnan(global_mean):
            global_mean = 0.0
            
        self.col_means_ = np.nan_to_num(self.col_means_, nan=global_mean)
        
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        X_filled = np.nan_to_num(X_filled, nan=global_mean)
        
        missing_mask = np.isnan(X)
        
        for _ in range(self.max_iter):
            X_old = X_filled.copy()
            corrupt_mask = rng.rand(*X_filled.shape) < self.corruption_rate
            
            X_corrupted = X_filled.copy()
            X_corrupted[corrupt_mask] = np.nan
            X_corrupted = np.where(np.isnan(X_corrupted), self.col_means_, X_corrupted)
            X_corrupted = np.nan_to_num(X_corrupted, nan=global_mean)
            
            Y_train = X_filled.copy()
            if Y_train.ndim == 2 and Y_train.shape[1] == 1:
                Y_train = np.ravel(Y_train)
            
            if hasattr(self.model, 'estimators_') and len(self.model.estimators_) > 0:
                all_tree_preds = [tree.predict(X_filled) for tree in self.model.estimators_]
                weights = self._calculate_weights(all_tree_preds)
                self.model.fit(X_corrupted, Y_train, sample_weight=weights)
            else:
                self.model.fit(X_corrupted, Y_train)
                
            preds = self.model.predict(X_filled)
            if preds.ndim == 1 and X_filled.shape[1] > 1:
                preds = preds.reshape(-1, 1)
                
            X_filled = np.where(missing_mask, preds, X_old)
            X_filled = np.nan_to_num(X_filled, nan=global_mean)
            
            num = np.linalg.norm(X_filled[missing_mask] - X_old[missing_mask])
            den = np.linalg.norm(X_old[missing_mask]) + 1e-8
            if (num / den) < self.tol:
                break
                
        return self

    def transform(self, X):
        X_filled = np.where(np.isnan(X), self.col_means_, X)
        global_mean = np.nanmean(self.col_means_)
        if np.isnan(global_mean):
            global_mean = 0.0
            
        X_filled = np.nan_to_num(X_filled, nan=global_mean)
        missing_mask = np.isnan(X)
        
        for _ in range(self.max_iter):
            preds = self.model.predict(X_filled)
            if preds.ndim == 1 and X_filled.shape[1] > 1:
                preds = preds.reshape(-1, 1)
                
            X_filled = np.where(missing_mask, preds, X_filled)
            X_filled = np.nan_to_num(X_filled, nan=global_mean)
            
        return X_filled


from joblib import Parallel, delayed

class ChARFImputer:
    def __init__(self, window_size=5, n_prev=2, n_chains=3, n_estimators=10, random_state=42, n_jobs=-1):
        self.window_size = window_size
        self.n_prev = n_prev
        self.n_chains = n_chains
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.col_means_ = None
        self.trained_models_ = {}
        self.permutations_ = []

    def _process_chain_fit(self, X, permutation, chain_idx):
        X_filled = X.copy()
        n_features = X.shape[1]
        n_windows = int(np.ceil(n_features / self.window_size))
        
        windows = []
        for i in range(n_windows):
            start = i * self.window_size
            end = min((i + 1) * self.window_size, n_features)
            windows.append(np.arange(start, end))
            
        models_for_chain = {}
        
        for i in range(len(permutation)):
            curr_idx = permutation[i]
            target_cols = windows[curr_idx]
            
            feature_cols = list(target_cols)
            for j in range(1, self.n_prev + 1):
                if i - j >= 0:
                    prev_idx = permutation[i - j]
                    feature_cols.extend(windows[prev_idx])
                    
            X_sub = X_filled[:, feature_cols]
            Y_sub = X_filled[:, target_cols]
            
            mask_complete = ~np.isnan(X_sub).any(axis=1)
            if np.sum(mask_complete) > 0:
                X_train = X_sub[mask_complete]
                Y_train = Y_sub[mask_complete]
                
                rng = np.random.RandomState(self.random_state + i + chain_idx)
                corrupt_mask = rng.rand(*X_train.shape) < 0.2
                X_train_corrupted = X_train.copy()
                X_train_corrupted[corrupt_mask] = np.nan
                
                col_means = np.nanmean(X_train, axis=0)
                col_means = np.nan_to_num(col_means, nan=0.0)
                inds = np.where(np.isnan(X_train_corrupted))
                X_train_corrupted[inds] = np.take(col_means, inds[1])
                
                model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)
                
                if Y_train.ndim == 2 and Y_train.shape[1] == 1:
                    Y_train = np.ravel(Y_train)
                    
                model.fit(X_train_corrupted, Y_train)
                models_for_chain[curr_idx] = model
                
                missing_target_mask = np.isnan(X[:, target_cols])
                rows_with_missing = np.where(missing_target_mask.any(axis=1))[0]
                
                if len(rows_with_missing) > 0:
                    X_test = X_sub[rows_with_missing].copy()
                    t_inds = np.where(np.isnan(X_test))
                    
                    if len(t_inds[0]) > 0:
                        test_means = np.nanmean(X_filled[:, feature_cols], axis=0)
                        test_means = np.nan_to_num(test_means, nan=0.0)
                        X_test[t_inds] = np.take(test_means, t_inds[1])
                        
                    preds = model.predict(X_test)
                    if len(target_cols) == 1:
                        preds = preds.reshape(-1, 1)
                        
                    for idx, row in enumerate(rows_with_missing):
                        m_cols = np.where(np.isnan(X[row, target_cols]))[0]
                        X_filled[row, target_cols[m_cols]] = preds[idx, m_cols]
                        
        return models_for_chain

    def fit(self, X, y=None):
        self.col_means_ = np.nanmean(X, axis=0)
        self.col_means_ = np.nan_to_num(self.col_means_, nan=0.0)
        n_features = X.shape[1]
        n_windows = int(np.ceil(n_features / self.window_size))
        rng = np.random.RandomState(self.random_state)
        
        self.permutations_ = [np.arange(n_windows), np.arange(n_windows)[::-1]]
        while len(self.permutations_) < self.n_chains:
            self.permutations_.append(rng.permutation(n_windows))
            
        for idx, perm in enumerate(self.permutations_):
            self.trained_models_[idx] = self._process_chain_fit(X, perm, idx)
            
        return self

    def _process_chain_transform(self, X, permutation, models_for_chain):
        X_filled = X.copy()
        n_features = X.shape[1]
        n_windows = int(np.ceil(n_features / self.window_size))
        
        windows = []
        for i in range(n_windows):
            start = i * self.window_size
            end = min((i + 1) * self.window_size, n_features)
            windows.append(np.arange(start, end))
            
        for i in range(len(permutation)):
            curr_idx = permutation[i]
            target_cols = windows[curr_idx]
            
            feature_cols = list(target_cols)
            for j in range(1, self.n_prev + 1):
                if i - j >= 0:
                    prev_idx = permutation[i - j]
                    feature_cols.extend(windows[prev_idx])
                    
            X_sub = X_filled[:, feature_cols]
            missing_target_mask = np.isnan(X[:, target_cols])
            rows_with_missing = np.where(missing_target_mask.any(axis=1))[0]
            
            if len(rows_with_missing) > 0:
                if curr_idx in models_for_chain:
                    model = models_for_chain[curr_idx]
                    X_test = X_sub[rows_with_missing].copy()
                    t_inds = np.where(np.isnan(X_test))
                    
                    if len(t_inds[0]) > 0:
                        test_means = np.take(self.col_means_, [feature_cols[c] for c in t_inds[1]])
                        X_test[t_inds] = np.nan_to_num(test_means, nan=0.0)
                        
                    preds = model.predict(X_test)
                    if len(target_cols) == 1:
                        preds = preds.reshape(-1, 1)
                        
                    for idx, row in enumerate(rows_with_missing):
                        m_cols = np.where(np.isnan(X[row, target_cols]))[0]
                        X_filled[row, target_cols[m_cols]] = preds[idx, m_cols]
                else:
                    for col in target_cols:
                        mask = np.isnan(X_filled[:, col])
                        X_filled[mask, col] = self.col_means_[col]
                        
        return X_filled

    def transform(self, X):
        filled_versions = Parallel(n_jobs=1)(
            delayed(self._process_chain_transform)(X, self.permutations_[idx], self.trained_models_[idx]) 
            for idx in range(len(self.permutations_))
        )
        return np.mean(filled_versions, axis=0)