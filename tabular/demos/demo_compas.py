from pathlib import Path

import numpy as np
import pandas as pd
from fairprivsynth import DatasetSpec, run_experiment
from fairprivsynth.utils import get_logger, setup_logging
from fairprivsynth.variants import variant_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_DIR = HERE / "outputs" / "compas"
SEED = 42

KEY_METRICS = (
    "mean_ks", "mean_tvd", "correlation_difference",          
    "tstr_roc_auc",                                           
    "demographic_parity_diff", "equalized_odds_diff",        
    "mia_auc",                                                
)

setup_logging("INFO") 
log = get_logger("demo.compas")  


columns = ["sex", "age", "race", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count",
           "c_charge_degree", "c_charge_desc", "c_jail_in", "c_jail_out", "days_b_screening_arrest",
           "c_days_from_compas", "decile_score", "two_year_recid"] 
data = pd.read_csv(DATA / "compas-scores-two-years.csv", usecols=columns)
data["race"] = np.where(data["race"] == "African-American", "African-American", "other")

data["days_in_jail"] = (pd.to_datetime(data.pop("c_jail_out")) - pd.to_datetime(data.pop("c_jail_in"))).dt.days

charge_counts = data["c_charge_desc"].value_counts()
data["c_charge_desc"] = data["c_charge_desc"].where(data["c_charge_desc"].map(charge_counts) >= 50, "other")
log.info("loaded %d defendants x %d columns", len(data), data.shape[1])


spec = DatasetSpec(
    name="compas",
    label="two_year_recid",
    sensitive="race",
    positive_label=1, 
    min_group_count=50,
)

config = variant_config("copula", "both", seed=SEED).with_overrides(
    privacy={"target_sigma": 0.16},               
    generation={"label_repair_strength": 0.5}, 
)


result = run_experiment(
    data,
    spec,
    config,
    out_dir=str(OUT_DIR),
    name="COMPAS recidivism (copula, fairness + privacy)",
    cv_folds=5,
    noise_levels=True, 
    thresholds={
        "max_mean_ks": 0.10,                  
        "max_tstr_drop": 0.10,                
        "max_demographic_parity_diff": 0.20, 
        "max_mia_auc": 0.60,                  
    },
    overwrite=True,
    verbose=True,
)
