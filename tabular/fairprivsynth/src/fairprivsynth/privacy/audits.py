"""Latent-space audits ported from the original implementation.

NOTE: ``run_membership_inference_audit`` is *not* a membership-inference attack in the usual sense
(there is no members / non-members split): it asks whether a linear probe can tell a real latent
code from its own noised copy. It is kept for backward compatibility and exposed under the honest
alias ``latent_distinguishability_audit``. Real MIA / AIA live in ``evaluation.privacy``.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_predict


def latent_distinguishability_audit(z_real, z_private, cv: int = 5, seed: int = 0) -> dict:
    """Probe accuracy for 'real latent vs its noised copy'. ``cv>1`` (default) uses held-out
    predictions; ``cv<=1`` reproduces the original implementation's in-sample accuracy."""
    X = np.vstack([z_real, z_private])
    y = np.hstack([np.ones(len(z_real)), np.zeros(len(z_private))])
    probe = LogisticRegression(max_iter=1000)
    if cv and cv > 1 and len(X) >= 2 * cv:
        from sklearn.model_selection import StratifiedKFold

        pred = cross_val_predict(probe, X, y, cv=StratifiedKFold(cv, shuffle=True, random_state=seed))
    else:
        probe.fit(X, y)
        pred = probe.predict(X)
    acc = float(accuracy_score(y, pred))
    return {
        "membership_inference_acc": acc,  # legacy key name
        "latent_distinguishability_acc": acc,
        "avg_latent_displacement": float(np.mean(np.linalg.norm(z_real - z_private, axis=1))),
        "attacker_advantage": float(max(0.0, acc - 0.5)),
        "note": "real-vs-own-noised-latent probe; NOT a membership-inference attack",
    }


run_membership_inference_audit = latent_distinguishability_audit  # backward-compatible name
