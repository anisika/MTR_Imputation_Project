import copy
import warnings
import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import KNNImputer, SimpleImputer

warnings.filterwarnings("ignore", category=UserWarning)


class MTRImputerWrapper:

  def __init__(
      self,
      mtr_model,
      n_blocks=3,
      max_iter=5,
      init_strategy="mean",
      n_neighbors=5,
      random_state=42,
  ):
    self.mtr_model = mtr_model
    self.n_blocks = n_blocks
    self.max_iter = max_iter
    self.init_strategy = init_strategy
    self.n_neighbors = n_neighbors
    self.random_state = random_state

    if self.init_strategy == "knn":
      self.imputer_init = KNNImputer(n_neighbors=self.n_neighbors)
    else:
      self.imputer_init = SimpleImputer(strategy="mean")

    self.models_ = []
    self.blocks_ = []

  def fit(self, X):
    X_imp = self.imputer_init.fit_transform(X)
    n_features = X.shape[1]

    if n_features <= 1:
      self.blocks_ = [np.arange(n_features)]
      self.models_ = [None]
      return self

    std_dev = np.std(X_imp, axis=0)
    valid_cols = std_dev > 1e-8
    corr_matrix = np.zeros((n_features, n_features))

    if np.any(valid_cols):
      corr_matrix_valid = np.atleast_2d(
          np.abs(np.corrcoef(X_imp[:, valid_cols].T))
      )
      corr_matrix_valid = np.nan_to_num(corr_matrix_valid, nan=0.0)
      idx = np.where(valid_cols)[0]
      for i, c1 in enumerate(idx):
        for j, c2 in enumerate(idx):
          corr_matrix[c1, c2] = corr_matrix_valid[i, j]

    actual_blocks = min(self.n_blocks, n_features)
    kmeans = KMeans(
        n_clusters=actual_blocks, random_state=self.random_state, n_init=5
    )
    clusters = kmeans.fit_predict(corr_matrix)

    unique_clusters = np.unique(clusters)
    if len(unique_clusters) < actual_blocks:
      self.blocks_ = np.array_split(np.arange(n_features), actual_blocks)
    else:
      self.blocks_ = [np.where(clusters == k)[0] for k in range(actual_blocks)]

    self.models_ = []
    for k in range(len(self.blocks_)):
      target_cols = self.blocks_[k]
      if len(target_cols) == 0:
        self.models_.append(None)
        continue

      input_cols = np.setdiff1d(np.arange(n_features), target_cols)
      if len(input_cols) == 0:
        self.models_.append(None)
        continue

      Y_train = X_imp[:, target_cols]
      X_train = X_imp[:, input_cols]

      if Y_train.ndim == 1 or Y_train.shape[1] == 1:
        Y_train = Y_train.reshape(-1, 1)

      model = copy.deepcopy(self.mtr_model)
      model.fit(X_train, Y_train)
      self.models_.append(model)

    return self

  def transform(self, X):
    X_imp = self.imputer_init.transform(X)
    missing_mask = np.isnan(X)

    if not missing_mask.any() or X.shape[1] <= 1:
      return X_imp

    n_features = X.shape[1]

    for _ in range(self.max_iter):
      X_old = X_imp.copy()
      for k in range(len(self.blocks_)):
        target_cols = self.blocks_[k]
        if len(target_cols) == 0 or self.models_[k] is None:
          continue

        input_cols = np.setdiff1d(np.arange(n_features), target_cols)
        X_test = X_imp[:, input_cols]
        if X_test.shape[1] == 0:
          continue

        preds = self.models_[k].predict(X_test)
        if np.isnan(preds).any() or np.isinf(preds).any():
          preds = np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)

        preds = np.clip(preds, 0, 1)
        if preds.ndim == 1:
          preds = preds.reshape(-1, 1)

        for i, col in enumerate(target_cols):
          nans = missing_mask[:, col]
          X_imp[nans, col] = preds[nans, i]

      if np.linalg.norm(X_imp[missing_mask] - X_old[missing_mask]) < 1e-4:
        break

    if np.isnan(X_imp).any() or np.isinf(X_imp).any():
      X_imp = np.nan_to_num(X_imp, nan=0.0, posinf=0.0, neginf=0.0)
      imp_final = SimpleImputer(strategy="mean")
      X_imp = imp_final.fit_transform(X_imp)

    return X_imp