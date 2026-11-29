from pathlib import Path

import pandas as pd
from fairprivsynth import DatasetSpec, run_experiment
from fairprivsynth.cleaning import clean_strings
from fairprivsynth.utils import get_logger, setup_logging
from fairprivsynth.variants import variant_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_DIR = HERE / "outputs" / "adult"
SEED = 42

KEY_METRICS = (
    "mean_ks", "mean_tvd", "correlation_difference",          
    "tstr_roc_auc",                                           
    "demographic_parity_diff", "equalized_odds_diff",      
    "mia_auc",                                                
)

setup_logging("INFO") 
log = get_logger("demo.adult")  


data = clean_strings(pd.read_csv(DATA / "adult_10k.csv")) 
if len(data) > 10_000: 
    data = data.groupby(["income", "sex"], group_keys=False).sample(frac=10_000 / len(data), random_state=SEED)
log.info("loaded %d people x %d columns", len(data), data.shape[1])


spec = DatasetSpec(
    name="adult",
    label="income",
    sensitive="sex",
    positive_label=">50K",  
    min_group_count=20,
)


config = variant_config("copula", "both", seed=SEED).with_overrides(
    privacy={"target_sigma": 0.16},  # privacy noise level
)


result = run_experiment(
    data,
    spec,
    config,
    out_dir=str(OUT_DIR),
    name="Adult income (copula, fairness + privacy)",
    cv_folds=5,
    noise_levels=True, 
    thresholds={
        "max_mean_ks": 0.10,                
        "max_tstr_drop": 0.10,                
        "max_demographic_parity_diff": 0.15, 
        "max_mia_auc": 0.60,               
    },
    overwrite=True,
    verbose=True,
)
