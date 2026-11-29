from pathlib import Path

import pandas as pd
from fairprivsynth import DatasetSpec, run_experiment
from fairprivsynth.cleaning import clean_strings
from fairprivsynth.utils import get_logger, setup_logging
from fairprivsynth.variants import variant_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_DIR = HERE / "outputs" / "heart"
SEED = 42

KEY_METRICS = (
    "mean_ks", "mean_tvd", "correlation_difference",          
    "tstr_roc_auc",                                          
    "demographic_parity_diff", "equalized_odds_diff",        
    "mia_auc",                                                
)

setup_logging("INFO")  
log = get_logger("demo.heart")  

columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca",
           "thal", "num"]  
data = clean_strings(pd.read_csv(DATA / "processed.cleveland.data", header=None, names=columns)) 
data["target"] = (data.pop("num") > 0).map({True: "disease", False: "no disease"}) 
data["sex"] = data["sex"].map({1: "male", 0: "female"})
log.info("loaded %d patients x %d columns", len(data), data.shape[1])

spec = DatasetSpec(
    name="heart",
    label="target",
    sensitive="sex",
    positive_label="disease", 
    categorical=["cp", "restecg", "slope", "thal", "fbs", "exang"],  
    min_group_count=10,       
)


config = variant_config("copula", "both", seed=SEED).with_overrides(
    privacy={"target_sigma": 0.16},  
    generation={
        "marginal_calibration": True, 
        "label_repair_strength": 0.5, 
    },
)

result = run_experiment(
    data,
    spec,
    config,
    out_dir=str(OUT_DIR),
    name="Heart disease (copula, fairness + privacy)",
    cv_folds=5,
    noise_levels=True, 
    thresholds={
        "max_mean_ks": 0.12,                 
        "max_tstr_drop": 0.10,              
        "max_demographic_parity_diff": 0.20,  
        "max_mia_auc": 0.60,                  
    },
    overwrite=True,
    verbose=True,
)

