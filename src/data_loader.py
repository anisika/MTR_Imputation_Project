import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

def load_data(file_path, num_targets):
    df = pd.read_csv(file_path)
    
    X_raw = df.iloc[:, :-num_targets]
    Y_raw = df.iloc[:, -num_targets:]
    
    X_raw = X_raw.loc[:, X_raw.nunique() > 1]
    Y_raw = Y_raw.loc[:, Y_raw.nunique() > 1]
    
    return X_raw, Y_raw

def split_data(X, Y, test_size=0.2, random_state=42):
    return train_test_split(X, Y, test_size=test_size, random_state=random_state)

def simulate_mcar(X, missing_rate, random_state=42):
    np.random.seed(random_state)
    X_missing = X.copy()
    mask = np.random.rand(*X_missing.shape) < missing_rate
    X_missing.values[mask] = np.nan
    return X_missing

def simulate_mar(X, missing_rate, random_state=42):
  np.random.seed(random_state)
  X_missing = X.copy()
  n_rows, n_cols = X_missing.shape

  for j in range(n_cols):
    other_cols = [c for c in range(n_cols) if c != j]
    trigger_col = np.random.choice(other_cols) if len(other_cols) > 0 else j
    median_val = np.nanmedian(X.iloc[:, trigger_col])

    condition = X.iloc[:, trigger_col] > median_val
    valid_indices = np.where(condition)[0]

    n_missing_needed = max(1, int(n_rows * missing_rate))
    if len(valid_indices) > 0:
      missing_indices = np.random.choice(
          valid_indices,
          size=min(n_missing_needed, len(valid_indices)),
          replace=False,
      )
      X_missing.iloc[missing_indices, j] = np.nan

  return X_missing

def simulate_mnar(X, missing_rate, random_state=42):
    np.random.seed(random_state)
    X_missing = X.copy()
    n_rows, n_cols = X_missing.shape
    
    for j in range(n_cols):
        median_val = np.nanmedian(X_missing.iloc[:, j])
        
        condition = X_missing.iloc[:, j] > median_val
        valid_indices = np.where(condition)[0]
        
        n_missing_needed = int(n_rows * missing_rate)
        if len(valid_indices) > 0:
            missing_indices = np.random.choice(
                valid_indices, 
                size=min(n_missing_needed, len(valid_indices)), 
                replace=False
            )
            X_missing.iloc[missing_indices, j] = np.nan
            
    return X_missing

def prepare_pipeline_data(file_path, num_targets, missing_rate, missing_mechanism='MCAR', test_size=0.2, random_state=42):
    X_raw, Y_raw = load_data(file_path, num_targets)
    
    X_train_raw, X_test_raw, Y_train_raw, Y_test_raw = split_data(X_raw, Y_raw, test_size, random_state)
    
    cat_cols = X_train_raw.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) > 0:
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        X_train_raw[cat_cols] = encoder.fit_transform(X_train_raw[cat_cols])
        X_test_raw[cat_cols] = encoder.transform(X_test_raw[cat_cols])
    
    scaler_x = MinMaxScaler()
    X_train = pd.DataFrame(scaler_x.fit_transform(X_train_raw), columns=X_train_raw.columns, index=X_train_raw.index, dtype=np.float32)
    X_test = pd.DataFrame(scaler_x.transform(X_test_raw), columns=X_test_raw.columns, index=X_test_raw.index, dtype=np.float32)
    
    scaler_y = MinMaxScaler()
    Y_train = pd.DataFrame(scaler_y.fit_transform(Y_train_raw), columns=Y_train_raw.columns, index=Y_train_raw.index, dtype=np.float32)
    Y_test = pd.DataFrame(scaler_y.transform(Y_test_raw), columns=Y_test_raw.columns, index=Y_test_raw.index, dtype=np.float32)
    
    if missing_mechanism == 'MCAR':
        X_train_missing = simulate_mcar(X_train, missing_rate, random_state)
        X_test_missing = simulate_mcar(X_test, missing_rate, random_state)
    elif missing_mechanism == 'MAR':
        X_train_missing = simulate_mar(X_train, missing_rate, random_state)
        X_test_missing = simulate_mar(X_test, missing_rate, random_state)
    elif missing_mechanism == 'MNAR':
        X_train_missing = simulate_mnar(X_train, missing_rate, random_state)
        X_test_missing = simulate_mnar(X_test, missing_rate, random_state)
    else:
        X_train_missing, X_test_missing = X_train.copy(), X_test.copy()
        
    return X_train_missing, X_test_missing, X_train, X_test, Y_train, Y_test