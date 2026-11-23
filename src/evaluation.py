import warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


def calculate_mse(y_true, y_pred):
  return float(mean_squared_error(y_true, y_pred))


def calculate_mae(y_true, y_pred):
  return float(mean_absolute_error(y_true, y_pred))


def calculate_ucf(y_true, y_pred, delta=0.5):
  if y_true.ndim == 1:
    diff = np.abs(y_true - y_pred)
  else:
    diff = np.linalg.norm(y_true - y_pred, axis=1)
  return float(np.mean(diff >= (delta / 2.0)))


def calculate_correntropy(y_true, y_pred):
  return float(np.mean(1.0 - np.exp(-((y_true - y_pred) ** 2))))


def calculate_arrmse(y_true, y_pred, ref_mean=None):
  if y_true.ndim == 1:
    y_true, y_pred = y_true.reshape(-1, 1), y_pred.reshape(-1, 1)
  y_mean = np.mean(y_true, axis=0) if ref_mean is None else ref_mean
  num = np.sum((y_true - y_pred) ** 2, axis=0)
  den = np.sum((y_true - y_mean) ** 2, axis=0)

  rrmse = np.zeros_like(num, dtype=float)
  non_zero_mask = den > 1e-8
  if np.any(non_zero_mask):
    rrmse[non_zero_mask] = np.sqrt(num[non_zero_mask] / den[non_zero_mask])
  rrmse[~non_zero_mask] = np.where(num[~non_zero_mask] < 1e-8, 0.0, 1.0)
  return float(np.mean(rrmse))


def calculate_are(y_true, y_pred, ref_mean=None):
  if y_true.ndim == 1:
    y_true, y_pred = y_true.reshape(-1, 1), y_pred.reshape(-1, 1)
  y_mean = np.mean(y_true, axis=0) if ref_mean is None else ref_mean
  num = np.sum(np.abs(y_true - y_pred), axis=0)
  den = np.sum(np.abs(y_true - y_mean), axis=0)

  are = np.zeros_like(num, dtype=float)
  non_zero_mask = den > 1e-8
  if np.any(non_zero_mask):
    are[non_zero_mask] = num[non_zero_mask] / den[non_zero_mask]
  are[~non_zero_mask] = np.where(num[~non_zero_mask] < 1e-8, 0.0, 1.0)
  return float(np.mean(are))


def calculate_acc(y_true, y_pred):
  if y_true.ndim == 1:
    y_true, y_pred = y_true.reshape(-1, 1), y_pred.reshape(-1, 1)
  n_cols = y_true.shape[1]
  corrs = []
  for j in range(n_cols):
    y_t, y_p = y_true[:, j], y_pred[:, j]
    if len(y_t) < 2 or np.std(y_t) < 1e-8 or np.std(y_p) < 1e-8:
      corrs.append(0.0)
    else:
      c_val = np.corrcoef(y_t, y_p)[0, 1]
      corrs.append(0.0 if np.isnan(c_val) else float(c_val))
  return float(np.mean(corrs))


def calculate_nrmse(y_true, y_pred):
  rmse = np.sqrt(mean_squared_error(y_true, y_pred))
  std_val = np.std(y_true)
  return float(rmse / (std_val if std_val > 1e-10 else 1e-10))


def calculate_nrmse_missing(x_true, x_pred, mask):
  if not np.any(mask):
    return 0.0
  true_missing = x_true[mask]
  pred_missing = x_pred[mask]
  rmse = np.sqrt(mean_squared_error(true_missing, pred_missing))
  std_val = np.std(x_true)
  return float(rmse / (std_val if std_val > 1e-10 else 1e-10))


def calculate_wasserstein(x_true, x_pred):
  if x_true.ndim == 1:
    return float(wasserstein_distance(x_true, x_pred))
  n_cols = x_true.shape[1]
  distances = [
      wasserstein_distance(x_true[:, j], x_pred[:, j]) for j in range(n_cols)
  ]
  return float(np.mean(distances))


# 1. TOTAL EVALUATION
def evaluate_imputation_total(x_true, x_pred, x_miss):
  if isinstance(x_true, pd.DataFrame):
    x_true = x_true.values
  if isinstance(x_pred, pd.DataFrame):
    x_pred = x_pred.values
  if isinstance(x_miss, pd.DataFrame):
    x_miss = x_miss.values

  mask = np.isnan(x_miss)
  x_pred = np.clip(np.nan_to_num(x_pred, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)

  return {
      "MSE": calculate_mse(x_true, x_pred),
      "MAE": calculate_mae(x_true, x_pred),
      "NRMSE_Missing": calculate_nrmse_missing(x_true, x_pred, mask),
      "Wasserstein_Dist": calculate_wasserstein(x_true, x_pred),
      "UCF": calculate_ucf(x_true, x_pred),
      "Correntropy": calculate_correntropy(x_true, x_pred),
      "aRRMSE": calculate_arrmse(x_true, x_pred),
      "aRE": calculate_are(x_true, x_pred),
      "aCC": calculate_acc(x_true, x_pred),
      "R2_Score": float(r2_score(x_true, x_pred, multioutput="uniform_average")),
  }


# Backward compatibility alias
evaluate_imputation = evaluate_imputation_total


# 2. IMPUTE-ONLY EVALUATION (Strictly on missing cells)
def evaluate_imputation_only(x_true, x_pred, x_miss):
  if isinstance(x_true, pd.DataFrame):
    x_true = x_true.values
  if isinstance(x_pred, pd.DataFrame):
    x_pred = x_pred.values
  if isinstance(x_miss, pd.DataFrame):
    x_miss = x_miss.values

  mask = np.isnan(x_miss)
  x_pred = np.clip(np.nan_to_num(x_pred, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)

  if not np.any(mask):
    return {
        k: 0.0
        for k in [
            "MSE",
            "MAE",
            "NRMSE_Missing",
            "Wasserstein_Dist",
            "UCF",
            "Correntropy",
            "aRRMSE",
            "aRE",
            "aCC",
            "R2_Score",
        ]
    }

  true_m = x_true[mask]
  pred_m = x_pred[mask]

  n_cols = x_true.shape[1]
  rrmse_list, are_list, acc_list, r2_list, wass_list = [], [], [], [], []

  for j in range(n_cols):
    col_mask = mask[:, j]
    n_miss_col = np.sum(col_mask)
    if n_miss_col >= 1:
      yt_col = x_true[col_mask, j]
      yp_col = x_pred[col_mask, j]
      col_ref_mean = (
          np.mean(x_true[:, j]) if n_miss_col == 1 else np.mean(yt_col)
      )

      rrmse_list.append(calculate_arrmse(yt_col, yp_col, ref_mean=col_ref_mean))
      are_list.append(calculate_are(yt_col, yp_col, ref_mean=col_ref_mean))
      wass_list.append(float(wasserstein_distance(yt_col, yp_col)))

      den_r2 = np.sum((yt_col - col_ref_mean) ** 2)
      if den_r2 > 1e-8:
        r2_list.append(
            float(1.0 - (np.sum((yt_col - yp_col) ** 2) / den_r2))
        )
      else:
        r2_list.append(0.0)

      if n_miss_col >= 2 and np.std(yt_col) > 1e-8 and np.std(yp_col) > 1e-8:
        c_val = np.corrcoef(yt_col, yp_col)[0, 1]
        if not np.isnan(c_val):
          acc_list.append(float(c_val))

  if not acc_list and len(true_m) >= 2 and np.std(true_m) > 1e-8 and np.std(pred_m) > 1e-8:
    acc_val = float(np.corrcoef(true_m, pred_m)[0, 1])
  else:
    acc_val = float(np.mean(acc_list)) if acc_list else 0.0

  rows_with_missing = np.any(mask, axis=1)
  diff_masked = np.where(mask, (x_true - x_pred) ** 2, 0.0)
  row_norms = np.sqrt(np.sum(diff_masked[rows_with_missing], axis=1))
  ucf_imp = (
      float(np.mean(row_norms >= 0.25)) if np.any(rows_with_missing) else 0.0
  )

  return {
      "MSE": calculate_mse(true_m, pred_m),
      "MAE": calculate_mae(true_m, pred_m),
      "NRMSE_Missing": calculate_nrmse_missing(x_true, x_pred, mask),
      "Wasserstein_Dist": float(np.mean(wass_list)) if wass_list else 0.0,
      "UCF": ucf_imp,
      "Correntropy": calculate_correntropy(true_m, pred_m),
      "aRRMSE": float(np.mean(rrmse_list)) if rrmse_list else 0.0,
      "aRE": float(np.mean(are_list)) if are_list else 0.0,
      "aCC": acc_val,
      "R2_Score": float(np.mean(r2_list)) if r2_list else 0.0,
  }


# 3. PER-FEATURE EVALUATION
def evaluate_per_feature(x_true, x_pred, x_miss, feature_names=None):
  if isinstance(x_true, pd.DataFrame):
    if feature_names is None:
      feature_names = list(x_true.columns)
    x_true = x_true.values
  if isinstance(x_pred, pd.DataFrame):
    x_pred = x_pred.values
  if isinstance(x_miss, pd.DataFrame):
    x_miss = x_miss.values

  mask = np.isnan(x_miss)
  x_pred = np.clip(np.nan_to_num(x_pred, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
  n_cols = x_true.shape[1]
  if feature_names is None:
    feature_names = [f"Feature_{j}" for j in range(n_cols)]

  per_feature_records = []
  for j in range(n_cols):
    yt_total = x_true[:, j]
    yp_total = x_pred[:, j]
    col_mask = mask[:, j]
    n_miss = int(np.sum(col_mask))

    rec = {
        "Feature_Index": j,
        "Feature_Name": feature_names[j],
        "Missing_Count": n_miss,
        "Total_MSE": calculate_mse(yt_total, yp_total),
        "Total_MAE": calculate_mae(yt_total, yp_total),
        "Total_Wasserstein": float(wasserstein_distance(yt_total, yp_total)),
        "Total_UCF": calculate_ucf(yt_total, yp_total),
        "Total_Correntropy": calculate_correntropy(yt_total, yp_total),
        "Total_aRRMSE": calculate_arrmse(yt_total, yp_total),
        "Total_aRE": calculate_are(yt_total, yp_total),
        "Total_aCC": calculate_acc(yt_total, yp_total),
        "Total_R2": (
            float(r2_score(yt_total, yp_total))
            if np.std(yt_total) > 1e-8
            else 0.0
        ),
    }

    if n_miss >= 1:
      yt_imp = yt_total[col_mask]
      yp_imp = yp_total[col_mask]
      std_col = np.std(yt_total) if np.std(yt_total) > 1e-10 else 1e-10
      col_ref_mean = np.mean(yt_total) if n_miss == 1 else np.mean(yt_imp)
      den_r2 = np.sum((yt_imp - col_ref_mean) ** 2)

      rec.update({
          "Impute_MSE": calculate_mse(yt_imp, yp_imp),
          "Impute_MAE": calculate_mae(yt_imp, yp_imp),
          "Impute_NRMSE": float(
              np.sqrt(mean_squared_error(yt_imp, yp_imp)) / std_col
          ),
          "Impute_Wasserstein": float(wasserstein_distance(yt_imp, yp_imp)),
          "Impute_UCF": calculate_ucf(yt_imp, yp_imp),
          "Impute_Correntropy": calculate_correntropy(yt_imp, yp_imp),
          "Impute_aRRMSE": calculate_arrmse(
              yt_imp, yp_imp, ref_mean=col_ref_mean
          ),
          "Impute_aRE": calculate_are(yt_imp, yp_imp, ref_mean=col_ref_mean),
          "Impute_aCC": (
              calculate_acc(yt_imp, yp_imp) if n_miss >= 2 else np.nan
          ),
          "Impute_R2": (
              float(1.0 - (np.sum((yt_imp - yp_imp) ** 2) / den_r2))
              if den_r2 > 1e-8
              else 0.0
          ),
      })
    else:
      for k in [
          "Impute_MSE",
          "Impute_MAE",
          "Impute_NRMSE",
          "Impute_Wasserstein",
          "Impute_UCF",
          "Impute_Correntropy",
          "Impute_aRRMSE",
          "Impute_aRE",
          "Impute_aCC",
          "Impute_R2",
      ]:
        rec[k] = np.nan

    per_feature_records.append(rec)
  return per_feature_records


# 4. TARGET EVALUATION
def evaluate_mtr(y_true, y_pred):
  if isinstance(y_true, pd.DataFrame):
    y_true = y_true.values
  if isinstance(y_pred, pd.DataFrame):
    y_pred = y_pred.values
  y_pred = np.clip(np.nan_to_num(y_pred, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)

  return {
      "MSE": calculate_mse(y_true, y_pred),
      "MAE": calculate_mae(y_true, y_pred),
      "NRMSE_Missing": calculate_nrmse(y_true, y_pred),
      "Wasserstein_Dist": calculate_wasserstein(y_true, x_pred=y_pred),
      "UCF": calculate_ucf(y_true, y_pred),
      "Correntropy": calculate_correntropy(y_true, y_pred),
      "aRRMSE": calculate_arrmse(y_true, y_pred),
      "aRE": calculate_are(y_true, y_pred),
      "aCC": calculate_acc(y_true, y_pred),
      "R2_Score": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
  }