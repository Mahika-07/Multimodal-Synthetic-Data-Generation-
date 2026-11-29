from pathlib import Path

import numpy as np
import pandas as pd
from fairprivsynth import DatasetSpec, run_experiment
from fairprivsynth.utils import get_logger, setup_logging
from fairprivsynth.variants import variant_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT_DIR = HERE / "outputs" / "german"
SEED = 123

setup_logging("INFO") 


columns = ["checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings", "employment",
           "installment_rate", "personal_status_sex", "other_debtors", "residence_since", "property", "age",
           "other_installment_plans", "housing", "existing_credits", "job", "num_dependents", "telephone",
           "foreign_worker", "credit"] 
data = pd.read_csv(DATA / "german.data", sep=r"\s+", header=None, names=columns)
data["credit"] = data["credit"].map({1: "good", 2: "bad"})

data["sex"] = np.where(data["personal_status_sex"].isin(["A91", "A93", "A94"]), "male", "female")


spec = DatasetSpec(
    name="german",
    label="credit",
    sensitive="sex",
    positive_label="good", 
    min_group_count=20,
)


config = variant_config("copula", "both", seed=SEED).with_overrides(
    privacy={"target_sigma": 0.16}, 
)

result = run_experiment(
    data,
    spec,
    config,
    out_dir=str(OUT_DIR),
    name="German credit (copula, fairness + privacy)",
    noise_levels=True, 
    n_synthetic=1000,
    thresholds={
        "max_mean_ks": 0.10,                 
        "max_tstr_drop": 0.10,              
        "max_demographic_parity_diff": 0.15, 
        "max_mia_auc": 0.60,                  
    },
    overwrite=True,
    verbose=True,
)
