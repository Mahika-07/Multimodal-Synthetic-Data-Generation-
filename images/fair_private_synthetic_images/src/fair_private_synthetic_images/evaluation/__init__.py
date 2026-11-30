"""Evaluation, one module per objective (privacy / fairness / utility / quality) plus :func:`evaluate`, which runs what is relevant to
the generator's mode (``run="auto"``), everything that is possible (``run="all"``) or a list of sections.

Independence: an evaluation that uses only the generator's own encoders (its DINOv2 features, its probes) is marked
``independent=False``. Pass ``feature_fn`` (features for quality / utility / fairness classifiers), ``attribute_classifier``
(label preservation and composition audit) and ``attackers`` (privacy) built on models the generator never used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from . import fairness, privacy, quality, utility  # noqa: F401  (public submodules)
from ..utils import ConfigError, FairSynthError, logger

SECTIONS = ("privacy", "fairness", "utility", "quality")
AUTO = {"none": ("utility", "quality"), "privacy": ("privacy", "utility", "quality"), "fairness": ("fairness", "utility", "quality"),
        "privacy_fairness": SECTIONS}


@dataclass
class EvaluationReport:
    mode: str
    sections: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    skipped: Dict[str, str] = field(default_factory=dict)
    independence: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        out = [f"evaluation of mode={self.mode}; independence={self.independence}"]
        for sec, items in self.sections.items():
            out.append(f"===== {sec}")
            for name, v in items.items():
                out.append(f"--- {name}")
                out.append(v.round(4).to_string() if isinstance(v, pd.DataFrame) else str(v))
        out += [f"skipped {k}: {v}" for k, v in self.skipped.items()]
        out += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(out)

    def to_dict(self) -> dict:
        from ..latent import _clean
        return _clean({"mode": self.mode, "sections": self.sections, "skipped": self.skipped, "independence": self.independence,
                       "warnings": self.warnings})


def _batched(fn: Callable, u8: torch.Tensor, batch: int = 64) -> np.ndarray:
    return np.concatenate([np.asarray(torch.as_tensor(fn(u8[i:i + batch])).float()) for i in range(0, len(u8), batch)]) if len(u8) else np.zeros((0, 1))


def default_feature_fn(gen):
    """The generator's OWN semantic encoder (not independent)."""
    if gen.privacy is not None:
        return gen.privacy.encoder.encode
    if gen.latent is not None:
        ext, cfg = gen.latent.extractor, gen.latent.config
        from ..generation import compute_features
        dev = gen.latent.device or torch.device("cpu")
        return lambda u8: compute_features(ext, u8, cfg.feature_resolution, cfg.feature_batch, dev)[:, :ext.semantic_dim]
    return lambda u8: torch.as_tensor(gen.decoder.embed(u8))


def _syn_labels(meta: pd.DataFrame, col: str, fallback: str) -> np.ndarray:
    if col in meta.columns:
        return meta[col].to_numpy().astype(int)
    if fallback in meta.columns:
        return meta[fallback].to_numpy().astype(int)
    raise FairSynthError(f"synthetic metadata has no {col!r} / {fallback!r} column")


def evaluate(gen, synthetic=None, test_data=None, run="auto", attackers: Optional[Sequence] = None, attribute_classifier: Optional[Callable] = None,
             attribute_columns: Optional[Sequence[str]] = None, feature_fn: Optional[Callable] = None, feature_fn_independent: bool = False,
             train_data=None, gallery_per_id: int = 3, num_identities: int = 100, seed: int = 42, n_boot: int = 200,
             with_reconstruction: bool = True, audit_map: Optional[pd.DataFrame] = None) -> EvaluationReport:
    """Evaluate a fitted :class:`FairSyntheticGenerator` and a generated set ``synthetic = (images_u8, metadata)`` against UNTOUCHED real
    ``test_data`` (default: the test split made by fit).

    attribute_classifier: ``f(u8) -> (B, k)`` probabilities for ``attribute_columns`` (default [target, sensitive...]); should be
    independent of the generator. feature_fn: ``f(u8) -> (B, d)`` features for downstream classifiers / fidelity (default: the generator's
    own encoder, marked not independent; set ``feature_fn_independent=True`` when yours is). attackers: list of
    :class:`~fair_synthetic_images.evaluation.privacy.IdentityAttacker` (default: a feature-space attacker on the generator's own encoder).
    audit_map: the (confidential) output -> real-source table of this synthetic set (default: the latest generate()'s); needed for the
    released-set memorisation / source re-identification checks.
    """
    rep = EvaluationReport(gen.mode)
    if run == "auto":
        wanted = list(AUTO[gen.mode])
    elif run == "all":
        wanted = list(SECTIONS)
    else:
        wanted = [run] if isinstance(run, str) else list(run)
        bad = set(wanted) - set(SECTIONS)
        if bad:
            raise ConfigError(f"unknown evaluation sections {bad}; choose from {SECTIONS}, 'auto' or 'all'")
    test = test_data if test_data is not None else gen.splits.get("test")
    train = train_data if train_data is not None else gen.splits.get("train")
    if test is None or train is None:
        raise FairSynthError("evaluation needs real train data and UNTOUCHED real test data (fit made none: pass train_data= / test_data=)")
    if synthetic is None:
        raise FairSynthError("pass synthetic=(images, metadata) as returned by generate()")
    images, meta = synthetic
    R = int(images.shape[-1])
    ff = feature_fn or default_feature_fn(gen)
    ff_indep = bool(feature_fn is not None and feature_fn_independent)
    rep.independence["features"] = "independent (user feature_fn)" if ff_indep else "NOT independent (generator's own encoder)"
    if not ff_indep:
        rep.warnings.append("quality / utility / fairness classifiers use features of the generator's own encoder; pass an independent "
                            "feature_fn (and feature_fn_independent=True) for evidence that does not grade the generator with itself")
    u8_tr, u8_te = train.load_u8(R), test.load_u8(R)
    F_tr, F_te, F_syn = _batched(ff, u8_tr), _batched(ff, u8_te), _batched(ff, images)
    tcol = train.target_column
    y_syn = _syn_labels(meta, "target", tcol)

    # ---------------------------------------------------------------- quality
    if "quality" in wanted:
        Q_tr, Q_te, tag = F_tr, F_te, ""
        if len(np.unique(y_syn)) == 1:   # e.g. a rare-class-only set: compare like with like (real images of the SAME class only)
            c = int(np.unique(y_syn)[0])
            Q_tr, Q_te, tag = F_tr[train.target == c], F_te[test.target == c], f", class-matched: real {tcol}={c} only"
        n = min(len(F_syn), len(Q_te), len(Q_tr))
        rng = np.random.default_rng(seed)
        pick = lambda a: a[rng.choice(len(a), n, replace=False)]
        try:
            ref = quality.fidelity_with_reference(pick(Q_tr), pick(Q_te), pick(F_syn), pca_components=min(64, n - 1, F_tr.shape[1]), seed=seed, pca_fit=Q_tr)
            rep.sections["quality"] = {f"fidelity (train=A, test=B, equal sizes n={n}, PCA{tag})": pd.DataFrame(ref).T,
                                       "diversity (mean pairwise cos of normalised features)": {
                                           "real test": quality.mean_pairwise_cos(privacy._l2n(Q_te)),
                                           "synthetic": quality.mean_pairwise_cos(privacy._l2n(F_syn))}}
        except ValueError as e:
            rep.skipped["quality"] = f"too few images for the fidelity metrics: {e}"

    # ---------------------------------------------------------------- utility
    if "utility" in wanted:
        sec = {"downstream (balanced logistic regression on features, real test)":
               utility.downstream_table(F_tr, train.target, F_syn, y_syn, F_te, test.target, test.identity, n_boot=n_boot, seed=seed)}
        cols = list(attribute_columns) if attribute_columns else [c for c in [tcol, *train.sensitive_columns] if c in test.label_columns]
        syn_lab = np.stack([_syn_labels(meta, c, "target" if c == tcol else ("sensitive" if train.sensitive_columns and c == train.sensitive_columns[0] else c))
                            for c in cols], 1)
        if attribute_classifier is not None:
            s_te, s_syn = utility.classifier_scores(attribute_classifier, u8_te), utility.classifier_scores(attribute_classifier, images)
            rep.independence["attribute_classifier"] = "user supplied"
        else:
            from ..generation import LinearProbe
            probes = [LinearProbe().fit(F_tr, train.binary([c])[:, 0]) for c in cols]
            s_te = np.stack([p.decision(F_te) for p in probes], 1)
            s_syn = np.stack([p.decision(F_syn) for p in probes], 1)
            rep.independence["attribute_classifier"] = "probe on " + ("independent features" if ff_indep else "the generator's own features (NOT independent)")
        sec["label preservation (classifier trained on real train only)"] = utility.attribute_preservation(
            s_te, test.binary(cols), s_syn, syn_lab, cols, tcol)
        rep.sections["utility"] = sec

    # ---------------------------------------------------------------- fairness
    if "fairness" in wanted:
        if not train.has_sensitive:
            rep.skipped["fairness"] = "no sensitive attribute in the data"
        else:
            s_syn = _syn_labels(meta, "sensitive", train.sensitive_columns[0])
            names = tuple(test.sensitive_names)
            rows = {"trained on synthetic": (fairness.downstream_fairness(F_syn, y_syn, F_te, test.target, test.sensitive, group_names=names)
                                             if len(np.unique(y_syn)) == 2 else {"note": "undefined: the synthetic set has a single class"}),
                    "trained on real": fairness.downstream_fairness(F_tr, train.target, F_te, test.target, test.sensitive, group_names=names),
                    "trained on real + synthetic": fairness.downstream_fairness(np.vstack([F_tr, F_syn]), np.r_[train.target, y_syn], F_te,
                                                                                 test.target, test.sensitive, group_names=names)}
            sec = {"downstream group fairness on real test": pd.DataFrame(rows).T,
                   "intended composition of the synthetic set": pd.Series(np.bincount(2 * y_syn + s_syn, minlength=4) / max(len(y_syn), 1),
                                                                         index=["t0_s0", "t0_s1", "t1_s0", "t1_s1"]).round(4).to_dict()}
            grep = meta.attrs.get("generation_report")
            if grep is not None and hasattr(grep, "funnel"):
                sec["requested vs realised composition, quality-filter rejection per group"] = fairness.composition_and_rejection(grep)
            if attribute_classifier is not None and (not attribute_columns or len(attribute_columns) >= 2):
                probs = np.concatenate([np.asarray(attribute_classifier(images[i:i + 256]), float)[:, :2] for i in range(0, len(images), 256)])
                sec["composition audit (attribute_classifier columns 0, 1 = target, sensitive)"] = fairness.audit_composition(
                    lambda u: probs[:len(u)], images, y_syn, s_syn, batch=len(images))
                sec["composition audit (attribute_classifier columns 0, 1 = target, sensitive)"].pop("_probs", None)
            rep.sections["fairness"] = sec

    # ---------------------------------------------------------------- privacy
    if "privacy" in wanted:
        if train.identity is None or test.identity is None:
            rep.skipped["privacy"] = "no identity column: identity-based privacy evaluation impossible (see pipeline.PRIVACY_WITHOUT_IDENTITY)"
        else:
            _privacy_section(gen, rep, images, meta, train, test, u8_tr, u8_te, attackers, gallery_per_id, num_identities, seed, with_reconstruction,
                             audit_map)
    for sec in wanted:
        if sec not in rep.sections and sec not in rep.skipped:
            rep.skipped[sec] = "not applicable"
    return rep


def _privacy_section(gen, rep, images, meta, train, test, u8_tr, u8_te, attackers, gallery_per_id, num_identities, seed, with_reconstruction,
                     audit_map=None):
    from ..privacy import per_identity_fit_mask
    sec: Dict[str, Any] = {}
    eng = gen.privacy
    id_codes, uniques = pd.factorize(pd.Series(train.identity).astype(str), sort=True)   # same coding as the privacy engine
    fit_mask = eng.bank["fit"] if eng is not None and len(eng.bank["fit"]) == len(train) else per_identity_fit_mask(train.identity, 0.2, seed)
    if not attackers:
        attackers = [privacy.FeatureAttacker(default_feature_fn(gen), "generator-encoder attacker", independent=False)]
        rep.warnings.append("no attackers supplied: privacy was measured only with a cosine attacker on the generator's OWN encoder. "
                            "Supply an independent attacker (FaceNet for faces, MetricHeadAttacker on a different backbone, ...).")
    rep.independence["attackers"] = {a.name: bool(a.independent) for a in attackers}
    if not any(a.independent for a in attackers):
        rep.warnings.append("no independent privacy attacker: privacy results are NOT independent evidence")
    for a in attackers:
        a.fit(u8_tr, train.identity, fit_mask)
        if getattr(a, "val_accuracy", None) is not None and np.isfinite(getattr(a, "val_accuracy", np.nan)):
            sec[f"attacker sanity [{a.name}]"] = {"held-out photos of training identities identified": a.val_accuracy, "chance": 1 / len(uniques)}

    # (a) transformation on UNSEEN identities: probe anonymised, attacker holds gallery photos (privacy modes)
    if eng is not None:
        try:
            pos = test.binary([train.target_column])[:, 0] if train.target_column in eng.preserve else None
            probe_idx, gal_idx = privacy.select_probe_gallery(test.identity, gallery_per_id, num_identities, seed, prefer_positive=pos)
        except Exception as e:  # noqa: BLE001
            sec["unseen-identity attacks"] = f"skipped: {e}"
            probe_idx = None
        if probe_idx is not None:
            u8_p = test.load_u8(gen.privacy_config.image_resolution, indices=probe_idx)
            Zr, Cl = eng.features(u8_p)
            zs, zu = eng.split_latents(Zr, Cl)
            src = test.binary(eng.preserve)[probe_idx] if gen.privacy_config.match_source == "labels" else None
            zs2, zu2, info = eng.transform(zs, zu, seed=seed + 1, return_info=True, src_attrs=src)
            priv = eng.decoder.decode(eng.to_condition(zs2, zu2), [seed + i for i in range(len(probe_idx))])
            recon = eng.decoder.decode(eng.to_condition(zs, zu), [seed + i for i in range(len(probe_idx))]) if with_reconstruction else None
            R = int(images.shape[-1])
            rs = lambda x: torch.nn.functional.interpolate(x.float(), size=(R, R), mode="bilinear", align_corners=False, antialias=True).round().clamp(0, 255).to(torch.uint8)
            pid, gid = np.asarray(test.identity, dtype=object)[probe_idx], np.asarray(test.identity, dtype=object)[gal_idx]
            ref_cols = [c for c in eng.match if c != train.target_column]
            for a in attackers:
                E_real, E_gal = a.embed(u8_te[probe_idx]), a.embed(u8_te[gal_idx])
                E_priv = a.embed(rs(priv))
                E_rec = a.embed(rs(recon)) if recon is not None else None
                tab = privacy.unseen_identity_attacks(E_real, E_gal, E_priv, pid, gid, E_rec, test.binary(ref_cols)[probe_idx], test.binary(ref_cols)[gal_idx],
                                                     "same " + "/".join(ref_cols))
                sec[f"unseen-identity attacks [{a.name}]"] = tab
                if tab.attrs.get("weak_attacker"):
                    rep.warnings.append(f"attacker {a.name!r} barely re-identifies REAL photos: its low leakage numbers are weak evidence")
                groups = {c: test.binary([c])[probe_idx, 0] for c in train.sensitive_columns}
                if groups:
                    sec[f"per-group privacy [{a.name}]"] = privacy.per_group_privacy(E_priv, E_gal, pid, gid, tab.attrs["tau_far1"], groups)
            sec["guards on unseen probes"] = {"passed": float(info["guard_ok"].mean()), "mean_sim_to_source": float(np.nanmean(info["sim_to_source"])),
                                              "source_sim_limit": eng.identity_model.source_sim_limit,
                                              "mean_max_sim_to_train": float(np.nanmean(info["max_sim_to_train"])),
                                              "train_sim_limit": eng.identity_model.train_sim_limit}
        # (b) latent leakage on held-out photos of training identities
        b = eng.bank
        zs_t, zu_t = torch.as_tensor(b["zs"]), torch.as_tensor(b["zu"])
        zsp, zup = eng.transform(zs_t, zu_t, exclude=b["id_class"], seed=seed, src_attrs=b["attrs"])
        _, zun = eng.transform(zs_t, zu_t, replace_identity=False, seed=seed)
        d_a = gen.privacy_config.attr_dim
        reps = {"Z_raw (semantic encoder)": b["z_raw"], "Z_sensitive": b["zs"], "Z_utility": b["zu"], "  - attribute channel": b["zu"][:, :d_a],
                "  - style channel": b["zu"][:, d_a:], "Z_utility + noise": zun.numpy(), "Z_private = [new identity, Z_utility + noise]":
                torch.cat([zsp, zup], 1).numpy()}
        sec["latent leakage (probes fit on fit photos, scored on held-out photos of the same identities)"] = privacy.latent_leakage(
            reps, b["id_class"], b["attrs"], b["fit"], eng.preserve, train.target_column, gen.privacy_config.max_pos_weight)

    # (c) the released synthetic set: memorisation of training identities and source re-identification (any mode with identities)
    audit = audit_map if audit_map is not None else getattr(gen.last_report, "audit_map", None)
    if audit is None or len(audit) != len(images):
        sec["released set"] = "skipped: no audit map for this synthetic set (evaluate the set returned by the latest generate())"
    else:
        tr_ids = np.asarray(train.ids, dtype=object)
        pos_of = {str(v): i for i, v in enumerate(tr_ids)}
        if "real_source_identity" in audit.columns:
            src_ident = audit["real_source_identity"].to_numpy()
        else:
            src_ident = np.asarray(train.identity, dtype=object)[[pos_of[str(x)] for x in audit["real_source_image_id"]]]
        code_of = {u: i for i, u in enumerate(uniques)}
        src_code = np.array([code_of.get(str(x), -1) for x in src_ident])
        if (src_code < 0).any():
            rep.warnings.append(f"{int((src_code < 0).sum())} synthetic images have a source identity that is not in train_data; excluded from re-identification")
        mem_rows = privacy.memorisation_sample(id_codes, fit_mask, 3, seed)
        val_rows = np.where(~fit_mask)[0]
        for a in attackers:
            E_tr_img = a.embed(u8_tr[mem_rows])
            E_hold = a.embed(u8_te)
            E_syn = a.embed(images)
            nt = audit["nearest_train_id"].to_numpy() if "nearest_train_id" in audit.columns else None
            mem = privacy.memorisation(E_tr_img, id_codes[mem_rows], len(uniques), E_hold, E_syn, nt, seed=seed)
            thr = mem.pop("_thresholds")
            rel = privacy.release_reidentification(E_syn[src_code >= 0], src_code[src_code >= 0], E_tr_img, id_codes[mem_rows], len(uniques),
                                                   a.embed(u8_tr[val_rows]), id_codes[val_rows], thr["identity"])
            sec[f"released set: memorisation + source re-identification [{a.name}]"] = {**mem, **rel}
    rep.sections["privacy"] = sec
