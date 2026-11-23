import numpy as np
from sklearn.base import clone

class CIMImputer:
    def __init__(self, base_estimator):
        self.base_estimator = base_estimator
        self.models_ = {}
        self.imputation_order_ = []
        self.col_means_ = None

    def fit(self, X, y=None):
        X_imp = X.copy()
        n_samples, n_features = X_imp.shape
        
        self.col_means_ = np.nanmean(X_imp, axis=0)
        missing_counts = np.isnan(X_imp).sum(axis=0)
        
        self.imputation_order_ = np.argsort(missing_counts)
        self.imputation_order_ = [idx for idx in self.imputation_order_ if missing_counts[idx] > 0]
        
        if not self.imputation_order_:
            return self
            
        complete_cols = [idx for idx in range(n_features) if missing_counts[idx] == 0]
        current_features = list(complete_cols)
        
        if len(current_features) == 0:
            first_col = self.imputation_order_.pop(0)
            X_imp[:, first_col] = np.where(np.isnan(X_imp[:, first_col]), self.col_means_[first_col], X_imp[:, first_col])
            current_features.append(first_col)
            
        for target_col in self.imputation_order_:
            mask_missing = np.isnan(X_imp[:, target_col])
            mask_observed = ~mask_missing
            
            X_train = X_imp[mask_observed][:, current_features]
            Y_train = np.ravel(X_imp[mask_observed, target_col])
            
            model = clone(self.base_estimator)
            if len(X_train) > 0:
                model.fit(X_train, Y_train)
                self.models_[target_col] = model
                Y_pred = model.predict(X_imp[mask_missing][:, current_features])
                X_imp[mask_missing, target_col] = Y_pred
            
            current_features.append(target_col)
            
        return self

    def transform(self, X):
        X_imp = X.copy()
        n_features = X_imp.shape[1]
        
        for col in range(n_features):
            if col not in self.models_ and col not in self.imputation_order_:
                mask = np.isnan(X_imp[:, col])
                if np.any(mask):
                    X_imp[mask, col] = self.col_means_[col]

        complete_cols = [idx for idx in range(n_features) if idx not in self.imputation_order_]
        current_features = list(complete_cols)
        
        if len(current_features) == 0 and len(self.imputation_order_) > 0:
            first_col = self.imputation_order_[0]
            mask = np.isnan(X_imp[:, first_col])
            if np.any(mask):
                X_imp[mask, first_col] = self.col_means_[first_col]
            current_features.append(first_col)
            process_order = self.imputation_order_[1:]
        else:
            process_order = self.imputation_order_

        for target_col in process_order:
            mask_missing = np.isnan(X_imp[:, target_col])
            if np.any(mask_missing):
                if target_col in self.models_:
                    X_test = X_imp[mask_missing][:, current_features]
                    X_imp[mask_missing, target_col] = self.models_[target_col].predict(X_test)
                else:
                    X_imp[mask_missing, target_col] = self.col_means_[target_col]
            current_features.append(target_col)
            
        return X_imp