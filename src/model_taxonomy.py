# src/model_taxonomy.py

TAXONOMY_CATEGORIES = [
    "Standard Imputation",
    "Deep Learning Imputation",
    "Adaptation-Based MTR",
    "Transformation-Based MTR",
    "Custom Imputation Wrappers",
    "Chained Imputation (CIM)",
    "Neural Network MTR"
]

def get_model_category(model_name, original_category):
    """
    Maps a specific model name and its original category to the new taxonomy category 
    for the review paper.
    """
    model_name_lower = str(model_name).lower()
    orig_cat_lower = str(original_category).lower()
    
    # 1. Standard Imputation
    standard_models = ['constant', 'mean', 'knn', 'svd', 'softimpute', 'mice', 'missforest']
    if any(m in model_name_lower for m in standard_models) and 'mtr' not in model_name_lower:
        return "Standard Imputation"
        
    # 2. Deep Learning Imputation
    dl_imputation = ['dae', 'gain', 'lsml', 'mcul']
    if any(m in model_name_lower for m in dl_imputation):
        return "Deep Learning Imputation"
        
    # 5. Custom Imputation Wrappers
    custom_wrappers = ['parf', 'itarf', 'ditarf', 'charf', 'sleec']
    if any(m in model_name_lower for m in custom_wrappers):
        return "Custom Imputation Wrappers"
        
    # 6. CIM
    if 'cim' in model_name_lower:
        return "Chained Imputation (CIM)"
        
    # 7. Neural Network MTR
    nn_mtr = ['bpmll', 'mlp', 'mlrbf', 'crbm', 'mtfl', 'mtrsvr']
    if any(m in model_name_lower for m in nn_mtr):
        return "Neural Network MTR"
        
    # 3 & 4. Adaptation vs Transformation MTR
    # Rely on the original category if it contains 'Adaptation' or 'Transformation'
    
    if 'transformation' in orig_cat_lower:
        return "Transformation-Based MTR"
    
    if 'adaptation' in orig_cat_lower:
        return "Adaptation-Based MTR"
        
    # Fallbacks based on known lists if original category is missing/unhelpful
    transformation_models = [
        'brplus', 'binaryrelevance', 'crcmtr', 'drs', 'dstars', 'erc', 'eros', 'etros',
        'lift', 'mcrc', 'motc', 'mtas', 'mhserc', 'stacking', 'pfrc', 'pts', 'rcregressor',
        'rotf', 'rprf', 'randomlinear', 'randomtarget', 'trellis', 'sst', 'svrcc', 'svrrc',
        'tsf', 'mmerc'
    ]
    if any(m in model_name_lower for m in transformation_models):
        return "Transformation-Based MTR"
        
    adaptation_models = [
        'adtboost', 'akrf', 'brknn', 'clac', 'cml', 'cmr', 'cmtl', 'cwmtr', 'cov', 'fcmtl',
        'fire', 'gacc', 'hgm', 'iblr', 'lacova', 'lpkk', 'mkrr', 'mlcacl', 'mlkmpso', 'mltree',
        'mob', 'morf', 'mrots', 'mulam', 'nativemtrknn', 'okl', 'pcr', 'pct', 'pmm', 'rrr', 'tnbcc'
    ]
    if any(m in model_name_lower for m in adaptation_models):
        return "Adaptation-Based MTR"

    # Default fallback
    return "Other"

def get_base_estimator(model_name):
    """
    Extracts the base estimator name (e.g. 'rf', 'dt', 'hgb', 'svr') from transformation models
    if present. Returns None if it's an adaptation model or has no base estimator.
    """
    if '(' in model_name and ')' in model_name:
        base = model_name.split('(')[1].split(')')[0].strip().lower()
        if base in ['rf', 'dt', 'hgb', 'svr']:
            return base
    return None

def get_short_model_name(model_name):
    """
    Removes the base estimator part for cleaner grouping in some plots.
    e.g. "MhsERCRegressor (rf)" -> "MhsERCRegressor"
    """
    if '(' in model_name:
        return model_name.split('(')[0].strip()
    return model_name
