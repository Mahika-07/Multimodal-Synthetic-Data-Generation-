from pathlib import Path

import numpy as np
import pandas as pd
from fairprivsynth import DatasetSpec, run_experiment
from fairprivsynth.utils import get_logger, setup_logging
from fairprivsynth.variants import variant_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_DIR = HERE / "outputs" / "cirrhosis"
SEED = 42

KEY_METRICS = (
    "mean_ks", "mean_tvd", "correlation_difference",          
    "tstr_roc_auc",                                        
    "demographic_parity_diff", "equalized_odds_diff",         
    "mia_auc",                                               
)

setup_logging("INFO") 
log = get_logger("demo.cirrhosis") 


data = pd.read_csv(DATA / "cirrhosis.csv")
data = data.drop(columns=["ID", "N_Days"]) 
data["died"] = np.where(data.pop("Status") == "D", "yes", "no") 
data["Sex"] = data["Sex"].map({"F": "female", "M": "male"})
log.info("loaded %d patients x %d columns", len(data), data.shape[1])


spec = DatasetSpec(
    name="cirrhosis",
    label="died",
    sensitive="Sex",
    positive_label="yes",
    ordinal_columns=["Stage"],  
    min_group_count=5,          
)


config = variant_config("copula", "both", seed=SEED).with_overrides(
    privacy={"target_sigma": 0.16},  
    generation={
        "marginal_calibration": True, 
        "restore_missingness": True,   
                                       
    },
)


result = run_experiment(
    data,
    spec,
    config,
    out_dir=str(OUT_DIR),
    name="Cirrhosis (copula, fairness + privacy)",
    cv_folds=5,
    noise_levels=True, 
    thresholds={
        "max_mean_ks": 0.15,               
        "max_tstr_drop": 0.10,                
        "max_demographic_parity_diff": 0.40,  
        "max_mia_auc": 0.60,                  
    },
    overwrite=True,
    verbose=True,
)
