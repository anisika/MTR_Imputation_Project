import copy
import datetime
import gc
import json
import os
import shutil
import time
import warnings

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from src.data_loader import prepare_pipeline_data
import threadpoolctl

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

def generate_composite_mask(X, missing_rate=0.20, random_state=42):
  """Generates a realistic hybrid missingness mask combining MCAR, MAR, and MNAR

  so that the tuned hyperparameters generalize across all three regimes.
  """
  rng = np.random.RandomState(random_state)
  n_rows, n_cols = X.shape
  sub_rate = missing_rate / 3.0

  # 1) MCAR component (1/3 of missing cells)
  mask_mcar = rng.rand(n_rows, n_cols) < sub_rate

  # 2) MAR component (1/3 of missing cells)
  mask_mar = np.zeros((n_rows, n_cols), dtype=bool)
  if n_cols > 1:
    for j in range(n_cols):
      other_cols = [c for c in range(n_cols) if c != j]
      trig = rng.choice(other_cols)
      med = np.nanmedian(X[:, trig])
      cond_idx = np.where(X[:, trig] > med)[0]
      n_need = max(1, int(n_rows * sub_rate))
      if len(cond_idx) > 0:
        chosen = rng.choice(
            cond_idx, size=min(n_need, len(cond_idx)), replace=False
        )
        mask_mar[chosen, j] = True

  # 3) MNAR component (1/3 of missing cells)
  mask_mnar = np.zeros((n_rows, n_cols), dtype=bool)
  for j in range(n_cols):
    med = np.nanmedian(X[:, j])
    cond_idx = np.where(X[:, j] > med)[0]
    n_need = max(1, int(n_rows * sub_rate))
    if len(cond_idx) > 0:
      chosen = rng.choice(
          cond_idx, size=min(n_need, len(cond_idx)), replace=False
      )
      mask_mnar[chosen, j] = True

  return mask_mcar | mask_mar | mask_mnar


def prepare_fast_tuning_folds(
    X_train_full,
    max_rows=600,
    max_in_cols=55,
    max_out_single=3,
    n_blocks=3,
    random_state=42,
):
  """Precomputes 2 cross-validation folds of warm-started matrices and 3-block

  K-Means feature partitions ONCE per dataset to avoid redundant overhead.
  """
  rng = np.random.RandomState(random_state)
  n_samples, n_features = X_train_full.shape

  # Subsample rows if the dataset is massive (e.g., rf1, rf2, scm1d, scm20d)
  if n_samples > max_rows:
    row_idx = rng.choice(n_samples, size=max_rows, replace=False)
    X_work = X_train_full[row_idx].copy()
  else:
    X_work = X_train_full.copy()

  n_sub = X_work.shape[0]

  # Create 2 complementary validation masks for stable evaluation
  folds_data = []
  for fold_seed in [random_state, random_state + 101]:
    rng_f = np.random.RandomState(fold_seed)
    # 15% background missingness + 20% target validation mask
    bg_mask = generate_composite_mask(
        X_work, missing_rate=0.15, random_state=fold_seed
    )
    val_mask = (~bg_mask) & generate_composite_mask(
        X_work, missing_rate=0.20, random_state=fold_seed + 50
    )

    # Guarantee every column has at least 1 validation cell
    for j in range(n_features):
      if not np.any(val_mask[:, j]):
        avail = np.where(~bg_mask[:, j])[0]
        if len(avail) > 0:
          val_mask[rng_f.choice(avail), j] = True

    X_corrupt = X_work.copy()
    X_corrupt[bg_mask | val_mask] = np.nan

    # Warm-start with mean (identical to fair MTRImputerWrapper)
    imp = SimpleImputer(strategy='mean')
    X_imp0 = imp.fit_transform(X_corrupt)

    # Split rows into 70% fit / 30% eval inside the fold
    perm = rng_f.permutation(n_sub)
    split_pt = max(4, int(0.70 * n_sub))
    tr_rows, va_rows = perm[:split_pt], perm[split_pt:]

    folds_data.append({
        'X_tr_imp': X_imp0[tr_rows],
        'X_va_imp': X_imp0[va_rows],
        'X_va_true': X_work[va_rows],
        'val_mask_va': val_mask[va_rows],
    })

  # Compute correlation matrix & 3 K-Means blocks ONCE
  X_ref = folds_data[0]['X_tr_imp']
  std_dev = np.std(X_ref, axis=0)
  valid_cols = std_dev > 1e-8
  corr_matrix = np.zeros((n_features, n_features))
  if np.any(valid_cols):
    c_val = np.atleast_2d(
        np.nan_to_num(np.abs(np.corrcoef(X_ref[:, valid_cols].T)), nan=0.0)
    )
    idx = np.where(valid_cols)[0]
    corr_matrix[np.ix_(idx, idx)] = c_val

  actual_blocks = min(n_blocks, n_features)
  if actual_blocks <= 1:
    blocks = [np.arange(n_features)]
  else:
    km = KMeans(n_clusters=actual_blocks, random_state=random_state, n_init=5)
    clusters = km.fit_predict(corr_matrix)
    if len(np.unique(clusters)) < actual_blocks:
      blocks = np.array_split(np.arange(n_features), actual_blocks)
    else:
      blocks = [np.where(clusters == k)[0] for k in range(actual_blocks)]

  block_tasks = []
  for b_cols in blocks:
    if len(b_cols) == 0:
      continue
    in_cols = np.setdiff1d(np.arange(n_features), b_cols)
    if len(in_cols) == 0:
      continue

    # Select representative target columns for single-output learners (hgb, svr)
    if len(b_cols) > max_out_single:
      col_corr_scores = np.mean(corr_matrix[b_cols][:, in_cols], axis=1)
      top_out_idx = np.argsort(col_corr_scores)[-max_out_single:]
      b_cols_single = b_cols[top_out_idx]
    else:
      b_cols_single = b_cols

    # Cap native multi-output targets at 15 for speed on wide datasets
    if len(b_cols) > 15:
      col_corr_scores = np.mean(corr_matrix[b_cols][:, in_cols], axis=1)
      b_cols_native = b_cols[np.argsort(col_corr_scores)[-15:]]
    else:
      b_cols_native = b_cols

    # Select top correlated predictor columns if feature space > max_in_cols
    if len(in_cols) > max_in_cols:
      in_scores = np.max(corr_matrix[in_cols][:, b_cols_native], axis=1)
      in_cols_fast = in_cols[np.argsort(in_scores)[-max_in_cols:]]
    else:
      in_cols_fast = in_cols

    block_tasks.append({
        'in_cols': in_cols_fast,
        'out_native': b_cols_native,
        'out_single': b_cols_single,
    })

  return n_sub, folds_data, block_tasks



def evaluate_model_across_blocks(
    trial, model, is_native_multioutput, folds_data, block_tasks, row_cap=None
):
  block_losses = []

  for step_idx, task in enumerate(block_tasks):
    in_c = task['in_cols']
    out_c = task['out_native'] if is_native_multioutput else task['out_single']
    fold_losses = []

    for fold in folds_data:
      X_tr = fold['X_tr_imp'][:row_cap, in_c]
      Y_tr = fold['X_tr_imp'][:row_cap, out_c]
      X_va = fold['X_va_imp'][:, in_c]
      Y_va_true = fold['X_va_true'][:, out_c]
      mask_va = fold['val_mask_va'][:, out_c]

      if len(out_c) == 1:
        reg = copy.deepcopy(model)
        reg.fit(X_tr, Y_tr.ravel())
        preds = reg.predict(X_va).reshape(-1, 1)
      elif is_native_multioutput:
        reg = copy.deepcopy(model)
        reg.fit(X_tr, Y_tr)
        preds = reg.predict(X_va)
        if preds.ndim == 1:
          preds = preds.reshape(-1, 1)
      else:
        reg = MultiOutputRegressor(copy.deepcopy(model), n_jobs=1)
        reg.fit(X_tr, Y_tr)
        preds = reg.predict(X_va)

      preds = np.clip(
          np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
      )

      if np.any(mask_va):
        yt, yp = Y_va_true[mask_va], preds[mask_va]
      else:
        yt, yp = Y_va_true, preds

      mse_val = mean_squared_error(yt, yp)
      mae_val = mean_absolute_error(yt, yp)
      hybrid_loss = 0.85 * mse_val + 0.15 * (mae_val**2)
      fold_losses.append(hybrid_loss)

    block_losses.append(float(np.mean(fold_losses)))

    # Report intermediate block loss to Optuna Pruner
    running_mean = float(np.mean(block_losses))
    trial.report(running_mean, step=step_idx)
    if trial.should_prune():
      raise optuna.TrialPruned()

  return float(np.mean(block_losses))


def tune_single_dataset(
    file_path,
    num_targets,
    n_trials=35,
    timeout_per_model=45,
    save_dir='hyperparameters',
    backup_dir='hyperparameters_backup',
):
  os.makedirs(save_dir, exist_ok=True)
  dataset_name = os.path.basename(file_path).split('.')[0]
  t_start = time.time()


  json_path = os.path.join(save_dir, f'{dataset_name}_params.json')
  existing_params = {}
  if os.path.exists(json_path):
    os.makedirs(backup_dir, exist_ok=True)
    backup_path = os.path.join(backup_dir, f'{dataset_name}_params.json')
    if not os.path.exists(backup_path):
      shutil.copy2(json_path, backup_path)
    try:
      with open(json_path, 'r') as f:
        existing_params = json.load(f)
    except Exception:
      existing_params = {}

  # Load strictly the 80% training partition (zero test leakage)
  _, _, X_train_full_df, _, Y_train_df, _ = prepare_pipeline_data(
      file_path, num_targets, missing_rate=0.2, missing_mechanism='MCAR'
  )

  # Safeguard for datasets with < 3 features (such as arctic-lake where p=1, m=3)
  if X_train_full_df.shape[1] < 3:
    X_tune_matrix = pd.concat([X_train_full_df, Y_train_df], axis=1).values
  else:
    X_tune_matrix = X_train_full_df.values

  n_sub, folds_data, block_tasks = prepare_fast_tuning_folds(
      X_tune_matrix, random_state=42
  )
  n_fit_rows = folds_data[0]['X_tr_imp'].shape[0]

  best_params_dict = {}
  best_scores_dict = {}


  rf_leaf_max = max(2, min(8, n_fit_rows // 8))

  def obj_rf(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 20, 120),
        'max_depth': trial.suggest_int('max_depth', 4, 25),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 12),
        'min_samples_leaf': trial.suggest_int(
            'min_samples_leaf', 1, rf_leaf_max
        ),
        'max_features': trial.suggest_categorical(
            'max_features', [1.0, 'sqrt', 'log2', 0.7]
        ),
    }
    model = RandomForestRegressor(**params, n_jobs=-1, random_state=42)
    return evaluate_model_across_blocks(
        trial, model, True, folds_data, block_tasks
    )

  study_rf = optuna.create_study(
      direction='minimize',
      sampler=TPESampler(seed=42),
      pruner=MedianPruner(n_warmup_steps=1),
  )
  # Warm-start Optuna with previous RF params + strong default baseline
  if 'rf' in existing_params:
    old_rf = existing_params['rf']
    study_rf.enqueue_trial({
        'n_estimators': int(np.clip(old_rf.get('n_estimators', 40), 20, 120)),
        'max_depth': int(np.clip(old_rf.get('max_depth', 12), 4, 25)),
        'min_samples_split': int(
            np.clip(old_rf.get('min_samples_split', 2), 2, 12)
        ),
        'min_samples_leaf': int(
            np.clip(old_rf.get('min_samples_leaf', 1), 1, rf_leaf_max)
        ),
        'max_features': (
            old_rf.get('max_features', 1.0)
            if old_rf.get('max_features', 1.0) in [1.0, 'sqrt', 'log2', 0.7]
            else 1.0
        ),
    })
  study_rf.enqueue_trial({
      'n_estimators': 50,
      'max_depth': 12,
      'min_samples_split': 2,
      'min_samples_leaf': 2,
      'max_features': 'sqrt',
  })

  study_rf.optimize(
      obj_rf,
      n_trials=n_trials,
      timeout=timeout_per_model,
      show_progress_bar=False,
  )
  best_params_dict['rf'] = study_rf.best_params
  best_scores_dict['rf'] = study_rf.best_value


  dt_leaf_max = max(2, min(14, n_fit_rows // 5))

  def obj_dt(trial):
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 22),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 18),
        'min_samples_leaf': trial.suggest_int(
            'min_samples_leaf', 1, dt_leaf_max
        ),
        'max_features': trial.suggest_categorical(
            'max_features', [1.0, 'sqrt', 0.75]
        ),
        'ccp_alpha': trial.suggest_float('ccp_alpha', 0.0, 0.005),
    }
    model = DecisionTreeRegressor(**params, random_state=42)
    return evaluate_model_across_blocks(
        trial, model, True, folds_data, block_tasks
    )

  study_dt = optuna.create_study(
      direction='minimize',
      sampler=TPESampler(seed=42),
      pruner=MedianPruner(n_warmup_steps=1),
  )
  if 'dt' in existing_params:
    old_dt = existing_params['dt']
    study_dt.enqueue_trial({
        'max_depth': int(np.clip(old_dt.get('max_depth', 15), 3, 22)),
        'min_samples_split': int(
            np.clip(old_dt.get('min_samples_split', 2), 2, 18)
        ),
        'min_samples_leaf': int(
            np.clip(old_dt.get('min_samples_leaf', 1), 1, dt_leaf_max)
        ),
        'max_features': (
            old_dt.get('max_features', 1.0)
            if old_dt.get('max_features', 1.0) in [1.0, 'sqrt', 0.75]
            else 1.0
        ),
        'ccp_alpha': float(np.clip(old_dt.get('ccp_alpha', 0.0), 0.0, 0.005)),
    })
  study_dt.enqueue_trial({
      'max_depth': 8,
      'min_samples_split': 4,
      'min_samples_leaf': min(4, dt_leaf_max),
      'max_features': 1.0,
      'ccp_alpha': 0.0005,
  })

  study_dt.optimize(
      obj_dt,
      n_trials=n_trials,
      timeout=timeout_per_model,
      show_progress_bar=False,
  )
  best_params_dict['dt'] = study_dt.best_params
  best_scores_dict['dt'] = study_dt.best_value

  min_leaf_low = max(1, min(2, n_fit_rows // 20))
  min_leaf_high = max(3, min(22, n_fit_rows // 3))

  def obj_hgb(trial):
    params = {
        'max_iter': trial.suggest_int('max_iter', 25, 140),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float(
            'learning_rate', 0.015, 0.25, log=True
        ),
        'min_samples_leaf': trial.suggest_int(
            'min_samples_leaf', min_leaf_low, min_leaf_high
        ),
        'l2_regularization': trial.suggest_float(
            'l2_regularization', 1e-4, 5.0, log=True
        ),
    }
    model = HistGradientBoostingRegressor(**params, random_state=42)
    with threadpoolctl.threadpool_limits(limits=2):
      return evaluate_model_across_blocks(
          trial, model, False, folds_data, block_tasks
      )

  study_hgb = optuna.create_study(
      direction='minimize',
      sampler=TPESampler(seed=42),
      pruner=MedianPruner(n_warmup_steps=1),
  )
  if 'hgb' in existing_params:
    old_hgb = existing_params['hgb']
    study_hgb.enqueue_trial({
        'max_iter': int(np.clip(old_hgb.get('max_iter', 75), 25, 140)),
        'max_depth': int(np.clip(old_hgb.get('max_depth', 8), 3, 15)),
        'learning_rate': float(
            np.clip(old_hgb.get('learning_rate', 0.1), 0.015, 0.25)
        ),
        'min_samples_leaf': int(
            np.clip(
                old_hgb.get('min_samples_leaf', min(20, min_leaf_high)),
                min_leaf_low,
                min_leaf_high,
            )
        ),
        'l2_regularization': float(
            np.clip(old_hgb.get('l2_regularization', 1e-4), 1e-4, 5.0)
        ),
    })
  study_hgb.enqueue_trial({
      'max_iter': 65,
      'max_depth': 6,
      'learning_rate': 0.06,
      'min_samples_leaf': max(min_leaf_low, min(5, min_leaf_high)),
      'l2_regularization': 0.1,
  })

  study_hgb.optimize(
      obj_hgb,
      n_trials=n_trials,
      timeout=timeout_per_model,
      show_progress_bar=False,
  )
  best_params_dict['hgb'] = study_hgb.best_params
  best_scores_dict['hgb'] = study_hgb.best_value

  def obj_svr(trial):
    params = {
        'C': trial.suggest_float('C', 0.05, 25.0, log=True),
        'epsilon': trial.suggest_float('epsilon', 0.001, 0.08, log=True),
        'gamma': trial.suggest_categorical(
            'gamma', ['scale', 'auto', 0.005, 0.02, 0.1, 0.3]
        ),
    }
    model = SVR(**params)
    return evaluate_model_across_blocks(
        trial, model, False, folds_data, block_tasks, row_cap=300
    )

  study_svr = optuna.create_study(
      direction='minimize',
      sampler=TPESampler(seed=42),
      pruner=MedianPruner(n_warmup_steps=1),
  )
  if 'svr' in existing_params:
    old_svr = existing_params['svr']
    study_svr.enqueue_trial({
        'C': float(np.clip(old_svr.get('C', 5.0), 0.05, 25.0)),
        'epsilon': float(np.clip(old_svr.get('epsilon', 0.05), 0.001, 0.08)),
        'gamma': (
            old_svr.get('gamma', 'scale')
            if old_svr.get('gamma', 'scale')
            in ['scale', 'auto', 0.005, 0.02, 0.1, 0.3]
            else 'scale'
        ),
    })
  study_svr.enqueue_trial({'C': 2.0, 'epsilon': 0.015, 'gamma': 'scale'})

  study_svr.optimize(
      obj_svr,
      n_trials=n_trials,
      timeout=timeout_per_model,
      show_progress_bar=False,
  )
  best_params_dict['svr'] = study_svr.best_params
  best_scores_dict['svr'] = study_svr.best_value

  # Save newly optimized JSON file (after backup has been secured)
  with open(json_path, 'w') as f:
    json.dump(best_params_dict, f, indent=4)

  elapsed = time.time() - t_start
  print(
      f' [{datetime.datetime.now().strftime("%H:%M:%S")}] [DONE]'
      f' {dataset_name:<14} | Time: {elapsed:5.1f}s | Val Loss -> RF:'
      f' {best_scores_dict["rf"]:.4f}, DT: {best_scores_dict["dt"]:.4f}, HGB:'
      f' {best_scores_dict["hgb"]:.4f}, SVR: {best_scores_dict["svr"]:.4f}'
  )

  return best_params_dict

def main():
  datasets_config = {
      'andro.csv': 6,
      'arctic-lake.csv': 3,
      'atp1d.csv': 6,
      'atp7d.csv': 6,
      'edm.csv': 2,
      'enb.csv': 2,
      'friedman.csv': 4,
      'jura.csv': 3,
      'mp5spec.csv': 2,
      'mp6spec.csv': 2,
      'musicOrigin1.csv': 2,
      'musicOrigin2.csv': 2,
      'oes10.csv': 16,
      'oes97.csv': 16,
      'osales.csv': 12,
      'polymer.csv': 2,
      'rf1.csv': 8,
      'rf2.csv': 8,
      'scm1d.csv': 16,
      'scm20d.csv': 16,
      'scpf.csv': 3,
      'sf1.csv': 3,
      'sf2.csv': 3,
      'slump.csv': 3,
      'wq.csv': 14,
      'yacon.csv': 3,
  }

  save_dir = 'hyperparameters'
  backup_dir = 'hyperparameters_backup'
  os.makedirs(save_dir, exist_ok=True)
  summary_rows = []

  print('=====================================================================')
  print(
      ' STARTING FAST OPTUNA SELF-SUPERVISED IMPUTATION TUNER (26 DATASETS) '
  )
  print('=====================================================================')
  total_start = time.time()

  for filename, num_targets in datasets_config.items():
    file_path = os.path.join('datasets', filename)
    if not os.path.exists(file_path):
      print(f' [SKIP] {file_path} not found.')
      continue

    dataset_name = filename.split('.')[0]
    try:
      best_params = tune_single_dataset(
          file_path=file_path,
          num_targets=num_targets,
          n_trials=35,
          timeout_per_model=45,
          save_dir=save_dir,
          backup_dir=backup_dir,
      )
      for model_key, p_dict in best_params.items():
        summary_rows.append(
            {'Dataset': dataset_name, 'Model': model_key, **p_dict}
        )
      gc.collect()
    except Exception as e:
      print(f' [ERROR] Failed on {dataset_name}: {str(e)}')

  if summary_rows:
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(
        os.path.join(save_dir, 'best_hyperparameters_all_26_datasets.csv'),
        index=False,
    )

    for mech in ['MCAR', 'MAR', 'MNAR']:
      os.makedirs(f'results_classic/{mech}/comparison_tables', exist_ok=True)
      df_m = df_summary.copy()
      df_m['Mechanism'] = mech
      df_m.to_csv(
          f'results_classic/{mech}/comparison_tables/best_hyperparameters_final_{mech}.csv',
          index=False,
      )

  print('=====================================================================')
  print(
      ' ALL DATASETS TUNED SUCCESSFULLY IN'
      f' {(time.time() - total_start)/60:.2f} MINUTES!'
  )
  print(f' Previous JSON files backed up to: ./{backup_dir}/')
  print(f' New JSON files saved in: ./{save_dir}/{{dataset}}_params.json')
  print('=====================================================================')


if __name__ == '__main__':
  main()