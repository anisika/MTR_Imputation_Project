import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold
from sklearn.base import clone

class MultiTargetStackingRegressor:
    def __init__(self, base_estimator, meta_estimator, cv=2): 
        self.base_estimator = MultiOutputRegressor(base_estimator, n_jobs=1)
        self.meta_estimator = MultiOutputRegressor(meta_estimator, n_jobs=1)
        self.cv = cv

    def fit(self, X, Y):
        n_samples, n_targets = Y.shape
        Y_pred_cv = np.zeros((n_samples, n_targets))

        kf = KFold(n_splits=self.cv, shuffle=True, random_state=42)
        
        for train_idx, val_idx in kf.split(X):
            fold_model = clone(self.base_estimator)
            fold_model.fit(X[train_idx], Y[train_idx])
            Y_pred_cv[val_idx] = fold_model.predict(X[val_idx])

        self.base_estimator.fit(X, Y)

        X_meta = np.hstack((X, Y_pred_cv))
        self.meta_estimator.fit(X_meta, Y)
        
        return self

    def predict(self, X):
        Y_pred_base = self.base_estimator.predict(X)
        X_meta = np.hstack((X, Y_pred_base))
        return self.meta_estimator.predict(X_meta)