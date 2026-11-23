import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import BaseEstimator, RegressorMixin

class ADTBoostMTR(BaseEstimator, RegressorMixin):
    def __init__(self, n_estimators=50, learning_rate=1.0, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.root_pred_ = None
        self.splitters_ = []

    def fit(self, X, Y):
        n_samples, n_targets = Y.shape
        self.root_pred_ = np.mean(Y, axis=0)
        residuals = Y - self.root_pred_

        active_p_nodes = {0: np.ones(n_samples, dtype=bool)}
        self.splitters_ = []
        next_p_id = 1

        for _ in range(self.n_estimators):
            best_reduction = -1
            best_split = None

            for p_id, mask in active_p_nodes.items():
                if np.sum(mask) < 2:
                    continue

                X_sub = X[mask]
                res_sub = residuals[mask]

                stump = DecisionTreeRegressor(max_depth=1, random_state=self.random_state)
                stump.fit(X_sub, res_sub)

                if stump.tree_.node_count <= 1:
                    continue

                pred = stump.predict(X_sub)
                if pred.ndim == 1:
                    pred = pred.reshape(-1, 1)

                reduction = np.sum(res_sub**2) - np.sum((res_sub - pred)**2)

                if reduction > best_reduction:
                    best_reduction = reduction
                    tree = stump.tree_
                    feature = tree.feature[0]
                    threshold = tree.threshold[0]
                    left_child = tree.children_left[0]
                    right_child = tree.children_right[0]
                    pred_left = tree.value[left_child].reshape(-1) * self.learning_rate
                    pred_right = tree.value[right_child].reshape(-1) * self.learning_rate

                    best_split = {
                        'p_id': p_id,
                        'mask': mask,
                        'feature': feature,
                        'threshold': threshold,
                        'pred_left': pred_left,
                        'pred_right': pred_right
                    }

            if best_split is None:
                break

            p_id = best_split['p_id']
            mask = best_split['mask']
            feature = best_split['feature']
            threshold = best_split['threshold']
            pred_left = best_split['pred_left']
            pred_right = best_split['pred_right']

            left_mask = mask & (X[:, feature] <= threshold)
            right_mask = mask & (X[:, feature] > threshold)

            left_p_id = next_p_id
            right_p_id = next_p_id + 1
            next_p_id += 2

            self.splitters_.append({
                'parent_p_id': p_id,
                'feature': feature,
                'threshold': threshold,
                'left_p_id': left_p_id,
                'right_p_id': right_p_id,
                'pred_left': pred_left,
                'pred_right': pred_right
            })

            active_p_nodes[left_p_id] = left_mask
            active_p_nodes[right_p_id] = right_mask

            residuals[left_mask] -= pred_left
            residuals[right_mask] -= pred_right

        return self

    def predict(self, X):
        n_samples = X.shape[0]
        n_targets = self.root_pred_.shape[0]
        Y_pred = np.zeros((n_samples, n_targets)) + self.root_pred_

        active_p_nodes = {0: np.ones(n_samples, dtype=bool)}

        for splitter in self.splitters_:
            parent_p_id = splitter['parent_p_id']
            if parent_p_id not in active_p_nodes:
                continue

            parent_mask = active_p_nodes[parent_p_id]
            if not np.any(parent_mask):
                continue

            feature = splitter['feature']
            threshold = splitter['threshold']
            left_p_id = splitter['left_p_id']
            right_p_id = splitter['right_p_id']
            pred_left = splitter['pred_left']
            pred_right = splitter['pred_right']

            left_cond = X[:, feature] <= threshold
            left_mask = parent_mask & left_cond
            right_mask = parent_mask & (~left_cond)

            active_p_nodes[left_p_id] = left_mask
            active_p_nodes[right_p_id] = right_mask

            if np.any(left_mask):
                Y_pred[left_mask] += pred_left
            if np.any(right_mask):
                Y_pred[right_mask] += pred_right

        return Y_pred