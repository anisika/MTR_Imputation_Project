import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

class MTR_WD_Stacking(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator, meta_estimator, native_multi_target=False):
        self.base_estimator = base_estimator
        self.meta_estimator = meta_estimator
        self.native_multi_target = native_multi_target
        self.base_models_ = []
        self.meta_models_ = []
        self.n_targets_ = None

    def fit(self, X, y):
        self.n_targets_ = y.shape[1]
        n_samples = X.shape[0]

        y_pred_base = np.empty((n_samples, self.n_targets_), dtype=float)

        if self.native_multi_target:
            self.base_models_ = clone(self.base_estimator)
            self.base_models_.fit(X, y)
            y_pred_base = self.base_models_.predict(X)
        else:
            self.base_models_ = [clone(self.base_estimator) for _ in range(self.n_targets_)]
            for i in range(self.n_targets_):
                self.base_models_[i].fit(X, y[:, i])
                y_pred_base[:, i] = self.base_models_[i].predict(X)

        X_meta = np.hstack((X, y_pred_base))

        if self.native_multi_target:
            self.meta_models_ = clone(self.meta_estimator)
            self.meta_models_.fit(X_meta, y)
        else:
            self.meta_models_ = [clone(self.meta_estimator) for _ in range(self.n_targets_)]
            for i in range(self.n_targets_):
                self.meta_models_[i].fit(X_meta, y[:, i])

        return self

    def predict(self, X):
        n_samples = X.shape[0]
        y_pred_base = np.empty((n_samples, self.n_targets_), dtype=float)

        if self.native_multi_target:
            y_pred_base = self.base_models_.predict(X)
        else:
            for i in range(self.n_targets_):
                y_pred_base[:, i] = self.base_models_[i].predict(X)

        X_meta = np.hstack((X, y_pred_base))
        predictions = np.empty((n_samples, self.n_targets_), dtype=float)

        if self.native_multi_target:
            predictions = self.meta_models_.predict(X_meta)
        else:
            for i in range(self.n_targets_):
                predictions[:, i] = self.meta_models_[i].predict(X_meta)

        return predictions