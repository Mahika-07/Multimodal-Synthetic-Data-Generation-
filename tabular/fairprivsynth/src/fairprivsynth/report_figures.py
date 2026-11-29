"""Figures for evaluation reports: real vs synthetic distributions, correlation structure, per-group fairness,
membership-attack ROC curves and the privacy-noise trade-off.

Requires matplotlib (``pip install "fairprivsynth[plots]"``). Figures are drawn with matplotlib's object-oriented API
(:class:`matplotlib.figure.Figure` + the Agg canvas), so generating them never changes the global pyplot backend of an
interactive session or application.

Most users get these figures automatically: :meth:`EvaluationReport.save` and :meth:`CVReport.save` write them next to
the Markdown report (``figures="auto"``) and link them from a "Figures" section. The functions below can also be
called directly on any pair of tables.

Which real rows are shown: the **held-out** rows (never used for fitting) are the reference, exactly as for the
fidelity metrics. When the training rows are available they are drawn as a dashed outline as well: a synthetic
distribution that follows the training rows much more closely than the held-out rows can be a sign of memorisation.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("figures")

REAL_COLOR, SYNTH_COLOR = "#1f77b4", "#ff7f0e"
MISSING_LABEL, OTHER_LABEL = "(missing)", "(other)"


def matplotlib_available() -> bool:
    """True if matplotlib can be imported (the ``plots`` extra is installed)."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _new_figure(width: float, height: float):
    """A Figure attached to a non-interactive Agg canvas (no pyplot, no global backend change)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as e:  # pragma: no cover - exercised only without matplotlib
        raise ImportError('figures need matplotlib: pip install "fairprivsynth[plots]"') from e
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _save(fig, out_path: str, dpi: int) -> str:
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    log.info("wrote figure %s", out_path)
    return out_path


def _numeric(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)


def _category_shares(s: pd.Series) -> pd.Series:
    labels = s.astype(object).where(s.notna(), MISSING_LABEL).astype(str)
    return labels.value_counts(normalize=True)


def plot_marginal_distributions(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    out_path: str,
    train: pd.DataFrame | None = None,
    category_order: dict | None = None,
    column_scores: dict | None = None,
    max_columns: int = 24,
    max_categories: int = 12,
    bins: int = 30,
    dpi: int = 120,
) -> str | None:
    """Plot the distribution of every column in the real data and in the synthetic data.

    Numeric columns are drawn as density histograms on shared bins (synthetic filled, real held-out as a solid
    outline, real training rows as a dashed outline). Categorical and ordinal columns are drawn as grouped bars of
    category shares; missing values appear as ``(missing)`` and categories beyond ``max_categories`` (by real
    frequency) are pooled into ``(other)``.

    Args:
        real: Real reference rows (normally the held-out rows).
        synthetic: Synthetic rows.
        numeric_columns: Columns to draw as histograms.
        categorical_columns: Columns to draw as bar charts.
        out_path: PNG file to write.
        train: Optional real training rows, drawn as a dashed outline / third bar.
        category_order: Optional ``{column: [levels]}`` fixing the bar order (e.g. ordinal levels).
        column_scores: Optional ``{column: text}`` appended to each panel title (e.g. ``"KS 0.08"``).
        max_columns: Draw at most this many columns (numeric first, in the given order).
        max_categories: Categories shown per categorical column.
        bins: Histogram bins.
        dpi: Resolution of the PNG.

    Returns:
        ``out_path``, or ``None`` if there is no column to draw.
    """
    num = [c for c in numeric_columns if c in real and c in synthetic]
    cat = [c for c in categorical_columns if c in real and c in synthetic and c not in num]
    cols = (num + cat)[:max_columns]
    if len(num + cat) > max_columns:
        log.info("distribution figure limited to the first %d of %d columns", max_columns, len(num + cat))
    if not cols:
        return None
    ncols = min(3, len(cols))
    nrows = math.ceil(len(cols) / ncols)
    fig = _new_figure(4.6 * ncols, 3.2 * nrows + 0.6)
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    scores = column_scores or {}
    order = category_order or {}
    for ax, c in zip(axes, cols):
        title = c if c not in scores else f"{c}  ({scores[c]})"
        if c in num:
            r, s = _numeric(real[c]), _numeric(synthetic[c])
            t = _numeric(train[c]) if train is not None and c in train else np.array([])
            pool = np.concatenate([r, s, t])
            if len(pool) == 0:
                ax.set_axis_off()
                continue
            lo, hi = float(np.min(pool)), float(np.max(pool))
            if hi <= lo:  # constant column: one centred bin
                lo, hi = lo - 0.5, hi + 0.5
            edges = np.linspace(lo, hi, bins + 1)
            if len(s):
                ax.hist(s, bins=edges, density=True, color=SYNTH_COLOR, alpha=0.45, label="synthetic")
            if len(r):
                ax.hist(r, bins=edges, density=True, histtype="step", lw=1.8, color=REAL_COLOR, label="real (held-out)")
            if len(t):
                ax.hist(t, bins=edges, density=True, histtype="step", lw=1.2, ls="--", color=REAL_COLOR,
                        alpha=0.7, label="real (training)")  # fmt: skip
            ax.set_ylabel("density")
        else:
            series = {"real (held-out)": _category_shares(real[c]), "synthetic": _category_shares(synthetic[c])}
            if train is not None and c in train:
                series["real (training)"] = _category_shares(train[c])
            levels = [str(v) for v in order.get(c, [])] or list(series["real (held-out)"].index)
            levels += [v for v in series["synthetic"].index if v not in levels]
            if MISSING_LABEL in levels:  # missing always last
                levels = [v for v in levels if v != MISSING_LABEL] + [MISSING_LABEL]
            shown = levels[:max_categories]
            rows = {}
            for name, sh in series.items():
                sh = sh.reindex(levels, fill_value=0.0)
                vals = list(sh.loc[shown].to_numpy())
                if len(levels) > max_categories:
                    vals.append(float(sh.drop(index=shown).sum()))
                rows[name] = vals
            labels = shown + ([OTHER_LABEL] if len(levels) > max_categories else [])
            x = np.arange(len(labels))
            width = 0.8 / len(rows)
            styles = {
                "real (held-out)": dict(color=REAL_COLOR),
                "synthetic": dict(color=SYNTH_COLOR, alpha=0.8),
                "real (training)": dict(color="none", edgecolor=REAL_COLOR, ls="--", lw=1.0),
            }
            for i, (name, vals) in enumerate(rows.items()):
                ax.bar(x + (i - (len(rows) - 1) / 2) * width, vals, width, label=name, **styles[name])
            ax.set_xticks(x)
            ax.set_xticklabels([lbl if len(lbl) <= 14 else lbl[:13] + "…" for lbl in labels], rotation=35,
                               ha="right", fontsize=8)  # fmt: skip
            ax.set_ylabel("share of rows")
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes[len(cols) :]:
        ax.set_axis_off()
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1 : len(cols)]:  # collect every series once (bars and histograms label differently)
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in labels:
                handles.append(h)
                labels.append(lbl)
    fig.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)
    return _save(fig, out_path, dpi)


def plot_correlation_comparison(
    real: pd.DataFrame, synthetic: pd.DataFrame, numeric_columns: Sequence[str], out_path: str, dpi: int = 120
) -> str | None:
    """Pearson correlation matrices of the numeric columns: real, synthetic and their absolute difference.

    Returns:
        ``out_path``, or ``None`` with fewer than two numeric columns.
    """
    cols = [c for c in numeric_columns if c in real and c in synthetic]
    cols = [c for c in cols if pd.to_numeric(real[c], errors="coerce").nunique() > 1][:30]  # constants have no r
    if len(cols) < 2:
        return None
    cr = real[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).to_numpy()
    cs = synthetic[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).to_numpy()
    size = max(3.4, 0.38 * len(cols) + 1.6)
    fig = _new_figure(3 * size + 1.0, size + 0.4)
    axes = fig.subplots(1, 3)
    panels = [("real (held-out)", cr, "coolwarm", -1, 1), ("synthetic", cs, "coolwarm", -1, 1),
              ("|real - synthetic|", np.abs(cr - cs), "Reds", 0, 1)]  # fmt: skip
    for ax, (title, mat, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(cols, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle("Correlation between numeric columns", fontsize=11)
    return _save(fig, out_path, dpi)


def plot_group_fairness(fairness: dict, out_path: str, classifier: str | None = None, dpi: int = 120) -> str | None:
    """Per-group selection rate, true-positive rate and false-positive rate on the real held-out rows, for the
    downstream model trained on synthetic data (TSTR) and the one trained on real data (TRTR).

    Args:
        fairness: ``EvaluationReport.fairness``.
        out_path: PNG file to write.
        classifier: Downstream model to show (default: the first one with per-group results).

    Returns:
        ``out_path``, or ``None`` when no per-group classification results exist (no target, no sensitive
        attribute, or a regression target).
    """
    levels = (fairness or {}).get("classifier_level") or {}
    name = classifier if classifier in levels else next(iter(levels), None)
    if name is None:
        return None
    tstr = (levels[name].get("tstr") or {}).get("per_group") or {}
    trtr = (levels[name].get("trtr_reference") or {}).get("per_group") or {}
    groups = [g for g in tstr if g in trtr] or list(tstr)
    if not groups:
        return None
    rates = [("selection_rate", "selection rate P(ŷ = positive)"), ("tpr", "true-positive rate"),
             ("fpr", "false-positive rate")]  # fmt: skip
    fig = _new_figure(4.4 * len(rates), 3.4)
    axes = fig.subplots(1, len(rates))
    x = np.arange(len(groups))
    for ax, (key, label) in zip(axes, rates):
        for i, (model, src, color) in enumerate(
            [("trained on real (TRTR)", trtr, REAL_COLOR), ("trained on synthetic (TSTR)", tstr, SYNTH_COLOR)]
        ):
            vals = [np.nan if (g not in src or src[g].get(key) is None) else float(src[g][key]) for g in groups]
            ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=color, label=model)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(n={tstr.get(g, {}).get('n', '?')})" for g in groups], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(label, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle(f"Per-group outcomes of the downstream model ({name}) on real held-out rows", fontsize=10)
    return _save(fig, out_path, dpi)


def _roc(member: np.ndarray, score: np.ndarray):
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(member, score)
    return fpr, tpr, float(roc_auc_score(member, score))


def plot_membership_roc(
    mia: dict | None,
    out_path: str,
    mia_by_group: dict | None = None,
    min_group_count: int = 15,
    dpi: int = 120,
) -> str | None:
    """ROC curves of the distance-to-closest-synthetic-record membership attack, overall and per sensitive group.

    The attacker scores each real record by its distance to the nearest synthetic record and guesses "was in the
    training data" when it is close. A curve on the diagonal means the attacker cannot tell training rows from
    unseen (held-out) rows; a curve above it means synthetic rows sit closer to training rows. Per-group curves show
    whether some groups are more exposed. The right panel repeats the curves on log axes, which shows the low
    false-positive region where an attacker can single out records with few false alarms.

    Args:
        mia: ``{"score", "member"}`` arrays of the overall attack (``report.raw["mia"]``); the curve's AUC equals the
            report's ``mia_auc``.
        out_path: PNG file to write.
        mia_by_group: ``{"score", "member", "group"}`` arrays (``report.raw["mia_by_group"]``); per-group AUCs equal
            the report's per-group values.
        min_group_count: Groups with fewer members or non-members are not drawn (their AUC is not reported either).
        dpi: Resolution.

    Returns:
        ``out_path``, or ``None`` when no attack scores exist (no training rows available).
    """
    curves = []
    if mia is not None and len(np.unique(mia["member"])) == 2:
        fpr, tpr, auc = _roc(mia["member"], mia["score"])
        curves.append((f"all rows (AUC {auc:.3f}, n={len(mia['member'])})", fpr, tpr, "black", 2.2))
    if mia_by_group is not None:
        member = np.asarray(mia_by_group["member"])
        groups = np.asarray(mia_by_group["group"]).astype(str)
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
        for i, g in enumerate(sorted(set(groups))):
            sel = groups == g
            n_mem, n_non = int((member[sel] == 1).sum()), int((member[sel] == 0).sum())
            if n_mem < min_group_count or n_non < min_group_count:
                continue
            fpr, tpr, auc = _roc(member[sel], np.asarray(mia_by_group["score"])[sel])
            curves.append((f"group {g} (AUC {auc:.3f}, n={n_mem}+{n_non})", fpr, tpr, palette[i % len(palette)], 1.4))
    if not curves:
        return None
    fig = _new_figure(10.0, 4.6)
    ax_lin, ax_log = fig.subplots(1, 2)
    for label, fpr, tpr, color, lw in curves:
        ax_lin.plot(fpr, tpr, color=color, lw=lw, label=label)
        keep = fpr > 0
        ax_log.plot(fpr[keep], tpr[keep], color=color, lw=lw)
    ax_lin.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="chance (attacker guesses)")
    grid = np.logspace(-3, 0, 50)
    ax_log.plot(grid, grid, ls="--", color="grey", lw=1)
    ax_lin.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="false-positive rate (unseen rows flagged as training rows)",
               ylabel="true-positive rate (training rows detected)", title="ROC curve")  # fmt: skip
    ax_log.set(xscale="log", yscale="log", xlim=(1e-3, 1), ylim=(1e-3, 1.05), xlabel="false-positive rate (log)",
               ylabel="true-positive rate (log)", title="low false-positive region")  # fmt: skip
    for ax in (ax_lin, ax_log):
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.title.set_fontsize(10)
    handles, labels = ax_lin.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.suptitle("Membership-inference attack (distance to the closest synthetic record)", fontsize=10)
    return _save(fig, out_path, dpi)


_TRADEOFF_PANELS = (
    ("Privacy: membership-attack AUC (lower = safer)", ("mia_auc",), 0.5, "chance = 0.5"),
    ("Utility: model trained on synthetic data (TSTR)", ("tstr_score",), None, None),
    ("Fairness gaps of that model (lower = fairer)", ("demographic_parity_diff", "equalized_odds_diff"), None, None),
    ("Fidelity: mean KS distance (lower = closer)", ("mean_ks",), None, None),
)


def plot_noise_tradeoff(tradeoff: dict, out_path: str, dpi: int = 120) -> str | None:
    """Utility, fairness, fidelity and membership-attack AUC against the latent-noise level.

    Args:
        tradeoff: :meth:`fairprivsynth.evaluation.tradeoff.NoiseTradeoff.to_dict` output
            (``report.noise_tradeoff``).
        out_path: PNG file to write.
        dpi: Resolution.

    Returns:
        ``out_path``, or ``None`` when the sweep was skipped or has fewer than two levels.
    """
    rows = (tradeoff or {}).get("rows") or []
    if len(rows) < 2:
        return None
    x = np.array([r["target_sigma"] for r in rows], dtype=float)
    ref = tradeoff.get("reference") or {}
    current = tradeoff.get("current_target_sigma")
    colors = [SYNTH_COLOR, "#2ca02c"]
    fig = _new_figure(10.0, 7.0)
    axes = fig.subplots(2, 2).ravel()
    for ax, (title, keys, hline, hlabel) in zip(axes, _TRADEOFF_PANELS):
        drawn = False
        for key, color in zip(keys, colors):
            y = np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows])
            if np.all(np.isnan(y)):
                continue
            ax.plot(x, y, marker="o", color=color, label=f"synthetic: {key}")
            drawn = True
            if ref.get(key) is not None:
                ax.axhline(float(ref[key]), color=color, ls=":", lw=1.2, label=f"real-data model: {key}")
        if hline is not None and drawn:
            ax.axhline(hline, color="grey", ls="--", lw=1, label=hlabel)
        if current is not None and drawn:
            ax.axvline(float(current), color="black", ls="-.", lw=0.8, label="fitted model's level")
        if not drawn:
            ax.text(0.5, 0.5, "not available for this data", ha="center", va="center", transform=ax.transAxes,
                    fontsize=9, color="grey")  # fmt: skip
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("latent noise multiplier (target_sigma)", fontsize=8)
        if drawn:
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Privacy-noise trade-off (same model re-noised, no retraining)", fontsize=10)
    return _save(fig, out_path, dpi)


_CURVE_FAIRNESS = (
    ("demographic_parity_diff", "demographic-parity gap", SYNTH_COLOR, "-", "o", True),
    ("equalized_odds_diff", "equalized-odds gap", "#2ca02c", "--", "s", False),
)


def plot_tradeoff_curves(tradeoff: dict, out_path: str, dpi: int = 120) -> str | None:
    """Utility against privacy and utility against fairness, one point per latent-noise level.

    Uses the same sweep as :func:`plot_noise_tradeoff` (no extra computation). Left: TSTR score against the
    membership-attack AUC. Right: TSTR score against the demographic-parity and equalized-odds gaps. Points are joined
    in order of the noise level and labelled with it; the fitted model's own level is circled and the model trained on
    real data is drawn as a star (right panel) or a dotted line (left panel).

    Args:
        tradeoff: :meth:`fairprivsynth.evaluation.tradeoff.NoiseTradeoff.to_dict` output
            (``report.noise_tradeoff``).
        out_path: PNG file to write.
        dpi: Resolution.

    Returns:
        ``out_path``, or ``None`` when the sweep was skipped, has fewer than two levels or has no TSTR score.
    """
    rows = sorted((tradeoff or {}).get("rows") or [], key=lambda r: r["target_sigma"])
    if len(rows) < 2:
        return None

    def col(key):
        return np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows])

    sig, util = col("target_sigma"), col("tstr_score")
    if np.all(np.isnan(util)):
        return None
    ref = tradeoff.get("reference") or {}
    current = tradeoff.get("current_target_sigma")
    fig = _new_figure(10.0, 4.4)
    ax_p, ax_f = fig.subplots(1, 2)

    def curve(ax, x, color, label, ls="-", marker="o", labels=True):
        ok = ~(np.isnan(x) | np.isnan(util))
        if ok.sum() == 0:
            return False
        ax.plot(x[ok], util[ok], marker=marker, ls=ls, color=color, label=label)
        for xi, yi, si in zip(x[ok], util[ok], sig[ok]):
            if labels:
                ax.annotate(f"{si:g}", (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color)
            if current is not None and np.isclose(si, float(current)):
                ax.plot(xi, yi, marker="o", ms=13, mfc="none", mec="black", lw=0)
        return True

    drawn = curve(ax_p, col("mia_auc"), SYNTH_COLOR, "synthetic data, per noise level")
    if drawn:
        ax_p.axvline(0.5, color="grey", ls="--", lw=1, label="attack at chance (AUC 0.5)")
        if ref.get("tstr_score") is not None:
            ax_p.axhline(float(ref["tstr_score"]), color=REAL_COLOR, ls=":", lw=1.2, label="real-data model: TSTR")
        ax_p.legend(fontsize=7, frameon=False)
    else:
        ax_p.text(0.5, 0.5, "not available for this data", ha="center", va="center", transform=ax_p.transAxes,
                  fontsize=9, color="grey")  # fmt: skip
    ax_p.set_title("Utility vs privacy (better: up and to the left)", fontsize=9)
    ax_p.set_xlabel("membership-attack AUC (lower = safer)", fontsize=8)
    ax_p.set_ylabel("TSTR score (higher = more useful)", fontsize=8)

    any_f = False
    for key, label, color, ls, marker, labels in _CURVE_FAIRNESS:
        if curve(ax_f, col(key), color, f"synthetic: {label}", ls, marker, labels):
            any_f = True
            if ref.get(key) is not None and ref.get("tstr_score") is not None:
                ax_f.plot(float(ref[key]), float(ref["tstr_score"]), marker="*", ms=12, color=color, mec="black",
                          lw=0, label=f"real-data model: {label}")  # fmt: skip
    if any_f:
        ax_f.legend(fontsize=7, frameon=False)
    else:
        ax_f.text(0.5, 0.5, "not available for this data", ha="center", va="center", transform=ax_f.transAxes,
                  fontsize=9, color="grey")  # fmt: skip
    ax_f.set_title("Utility vs fairness (better: up and to the left)", fontsize=9)
    ax_f.set_xlabel("fairness gap of the synthetic-data model (lower = fairer)", fontsize=8)
    ax_f.set_ylabel("TSTR score (higher = more useful)", fontsize=8)
    for ax in (ax_p, ax_f):
        ax.tick_params(labelsize=7)
    fig.suptitle("Trade-off curves: each point is one noise level (labelled); circled = your model's level",
                 fontsize=10)  # fmt: skip
    return _save(fig, out_path, dpi)


def _short(name, n: int = 38) -> str:
    s = str(name)
    return s if len(s) <= n else s[: n - 1] + "…"


def _hbars(ax, labels, series: dict, colors: dict, xlabel: str, zero_line: bool = False) -> None:
    """Grouped horizontal bars, first label at the top."""
    y = np.arange(len(labels))[::-1]
    h = 0.8 / max(len(series), 1)
    for i, (name, vals) in enumerate(series.items()):
        ax.barh(y + (len(series) - 1) / 2 * h - i * h, vals, height=h, color=colors.get(name), label=name)
    ax.set_yticks(y, [lab if "\n" in str(lab) else _short(lab) for lab in labels], fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel(xlabel, fontsize=8)
    if zero_line:
        ax.axvline(0, color="black", lw=0.8)
    ax.legend(fontsize=7, frameon=True, framealpha=0.9, loc="lower right" if zero_line else "best")


def _explain_ok(part) -> bool:
    return isinstance(part, dict) and part.get("status") == "computed"


def plot_explain_utility(u: dict, out_path: str, dpi: int = 120, top: int = 12) -> str | None:
    """Share of the downstream model's SHAP importance per column: trained on real vs on synthetic rows."""
    if not _explain_ok(u) or not u.get("columns"):
        return None
    cols = u["columns"][:top]
    has_real = "real_share" in cols[0]
    tot = sum(c["synthetic"] for c in u["columns"]) or 1.0
    series = {"model trained on synthetic data": [c.get("synthetic_share", c["synthetic"] / tot) for c in cols]}
    if has_real:
        series = {"model trained on real data": [c["real_share"] for c in cols], **series}
    fig = _new_figure(7.5, 0.32 * len(cols) + 1.6)
    ax = fig.subplots()
    _hbars(ax, [c["column"] for c in cols], series,
           {"model trained on real data": REAL_COLOR, "model trained on synthetic data": SYNTH_COLOR},
           "share of the model's total importance (mean |SHAP|)")  # fmt: skip
    ax.set_title("What the downstream models rely on (held-out real rows)", fontsize=9)
    return _save(fig, out_path, dpi)


def plot_explain_fairness(f: dict, out_path: str, dpi: int = 120, top: int = 10) -> str | None:
    """Proxies of the sensitive attribute (left) and the per-column split of the group gap (right)."""
    f = f or {}
    p, g = f.get("proxies"), f.get("gap")
    comp = (g or {}).get("comparisons") or []
    panels = [x for x in (("p", p) if _explain_ok(p) and p.get("columns") else None,
                          ("g", g) if _explain_ok(g) and comp else None) if x]  # fmt: skip
    if not panels:
        return None
    rows = max(len((p or {}).get("columns", [])[:top]), len(comp[0]["columns"][:top]) if comp else 0)
    fig = _new_figure(5.2 * len(panels), 0.32 * rows + 1.8)
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    colors = {"trained on real data": REAL_COLOR, "trained on synthetic data": SYNTH_COLOR}
    for ax, (kind, part) in zip(axes, panels):
        if kind == "p":
            cols = part["columns"][:top]
            series = {f"trained on {k} data": [c[k] for c in cols] for k in ("real", "synthetic") if k in cols[0]}
            _hbars(ax, [c["column"] for c in cols], series, colors, "importance for predicting the group (mean |SHAP|)")
            ax.set_title("Which columns reveal the group (proxies)", fontsize=9)
        else:
            c0 = comp[0]
            cols = c0["columns"][:top]
            keys = [k for k in ("real", "synthetic") if k in c0["total"]]
            series = {f"trained on {k} data": [r[k] for r in cols] for k in keys}
            _hbars(ax, [r["column"] for r in cols], series, colors,
                   f"contribution to the gap ({c0['group']} minus {c0['reference']})", zero_line=True)  # fmt: skip
            tot = ", ".join(f"{k}-trained {c0['total'][k]:+.3f}" for k in keys)
            ax.set_title(f"Where the group gap comes from\n(total: {tot})", fontsize=9)
    return _save(fig, out_path, dpi)


def plot_explain_privacy(pv: dict, out_path: str, dpi: int = 120, top: int = 10) -> str | None:
    """Columns that drive training records' closeness to the synthetic data, and aggregate closeness shares."""
    if not _explain_ok(pv):
        return None
    bars = {"training records": pv["share_closer_to_synthetic_members"]}
    if "share_closer_to_synthetic_nonmembers" in pv:
        bars["held-out records"] = pv["share_closer_to_synthetic_nonmembers"]
    for grp, v in (pv.get("by_group") or {}).items():
        bars[f"training, {grp}"] = v["share_closer"]
    cols = (pv.get("columns") or [])[:top]
    fig = _new_figure(10.0 if cols else 5.0, max(0.32 * max(len(cols), len(bars)) + 1.8, 2.8))
    axes = np.atleast_1d(fig.subplots(1, 2 if cols else 1))
    ax = axes[0]
    y = np.arange(len(bars))[::-1]
    ax.barh(y, list(bars.values()), color=[REAL_COLOR if k.startswith("held") else SYNTH_COLOR for k in bars])
    ax.set_yticks(y, [_short(k) for k in bars], fontsize=7)
    ax.set_xlim(0, 1)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("share whose nearest synthetic record is closer than their nearest real record", fontsize=7)
    ax.set_title("How often a synthetic row is the closest neighbour", fontsize=9)
    if cols:
        ax2 = axes[1]
        y2 = np.arange(len(cols))[::-1]
        ax2.barh(y2, [c["importance"] for c in cols], color="#7f7f7f")
        ax2.set_yticks(y2, [_short(c["column"]) for c in cols], fontsize=7)
        ax2.tick_params(axis="x", labelsize=7)
        r2 = (pv.get("surrogate") or {}).get("out_of_fold_r2")
        ax2.set_xlabel("importance for closeness to the synthetic data (mean |SHAP|)", fontsize=7)
        ax2.set_title("Which columns make records closer" + (f" (surrogate R² {r2:.2f})" if r2 is not None else ""),
                      fontsize=9)  # fmt: skip
    return _save(fig, out_path, dpi)


def plot_explain_generator(gen: dict, out_path: str, dpi: int = 120, top: int = 12) -> str | None:
    """Real vs model dependence of the most-changed column pairs (left) and each column's shared share (right)."""
    if not _explain_ok(gen) or not gen.get("pairs"):
        return None
    pairs = gen["pairs"][:top]
    share = [] if gen.get("full_rank") else gen.get("columns", [])[:top]
    fig = _new_figure(11.0 if share else 6.0, 0.5 * max(len(pairs), len(share)) + 1.8)
    axes = np.atleast_1d(fig.subplots(1, 2 if share else 1))
    labels = [f"{_short(q['a'], 34)}\n~ {_short(q['b'], 34)}" for q in pairs]
    _hbars(axes[0], labels, {"real data": [q["real"] for q in pairs], "fitted model": [q["model"] for q in pairs]},
           {"real data": REAL_COLOR, "fitted model": SYNTH_COLOR}, "dependence (normal-score correlation)",
           zero_line=True)  # fmt: skip
    axes[0].set_title("Column pairs the model changed most", fontsize=9)
    if share:
        y = np.arange(len(share))[::-1]
        axes[1].barh(y, [c["shared_share"] for c in share], color=SYNTH_COLOR)
        axes[1].set_yticks(y, [_short(c["column"]) for c in share], fontsize=7)
        axes[1].set_xlim(0, 1)
        axes[1].tick_params(axis="x", labelsize=7)
        axes[1].set_xlabel("share of the column's variation tied to other columns", fontsize=7)
        axes[1].set_title("Columns the model links least to the rest", fontsize=9)
    return _save(fig, out_path, dpi)


EXPLAIN_FIGURES = (("explain_utility", "utility", plot_explain_utility),
                   ("explain_fairness", "fairness", plot_explain_fairness),
                   ("explain_privacy", "privacy", plot_explain_privacy),
                   ("explain_generator", "generator", plot_explain_generator))  # fmt: skip


def collect_plot_data(prep, spec, holdout: pd.DataFrame, synthetic: pd.DataFrame, train=None) -> dict:
    """What a report needs to draw its figures (references to the frames, plus column roles and kinds)."""
    sentinels = set(spec.sentinel_columns())
    categorical = [c for c in list(prep.ordinal_maps) + list(prep.categorical_maps) if c not in sentinels]
    if not spec.sensitive_is_dummy:
        categorical.append(spec.sensitive)
    numeric = [c for c in prep.numeric_cols if c not in sentinels]
    if not spec.label_is_dummy:
        (numeric if prep.target_type == "regression" else categorical).append(spec.label)
    order = {c: list(prep.category_originals.get(c, {}).values()) for c in prep.ordinal_maps}
    return {"holdout": holdout, "synthetic": synthetic, "train": train, "numeric": numeric,
            "categorical": categorical, "order": order}  # fmt: skip


def _scores_from_fidelity(fidelity: dict) -> dict:
    out = {c: f"KS {v:.3f}" for c, v in (fidelity.get("ks_statistics") or {}).items()}
    out.update({c: f"TVD {v['tvd']:.3f}" for c, v in (fidelity.get("categorical") or {}).items() if "tvd" in v})
    return out


def write_report_figures(plot_data: dict, out_dir: str, fidelity: dict | None = None, fairness: dict | None = None,
                         dpi: int = 120, noise_tradeoff: dict | None = None,
                         explanations: dict | None = None) -> dict:  # fmt: skip
    """Write every applicable report figure into ``out_dir`` and return ``{name: path}``.

    Figures: ``distributions`` (always, if there are columns), ``correlations`` (two or more numeric columns),
    ``group_fairness`` (classification target and sensitive attribute), ``membership_roc`` (training rows
    available), ``noise_tradeoff`` (when the sweep was run), ``explain_utility`` / ``explain_fairness`` /
    ``explain_privacy`` / ``explain_generator`` (with ``evaluation.explain``, for each part that was computed).
    """
    figures = {}
    p = plot_marginal_distributions(
        plot_data["holdout"], plot_data["synthetic"], plot_data["numeric"], plot_data["categorical"],
        os.path.join(out_dir, "distributions.png"), train=plot_data.get("train"), category_order=plot_data.get("order"),
        column_scores=_scores_from_fidelity(fidelity or {}), dpi=dpi,
    )  # fmt: skip
    if p:
        figures["distributions"] = p
    num = [c for c in plot_data["numeric"] if c in plot_data["holdout"]]
    p = plot_correlation_comparison(plot_data["holdout"], plot_data["synthetic"], num,
                                    os.path.join(out_dir, "correlations.png"), dpi=dpi)  # fmt: skip
    if p:
        figures["correlations"] = p
    if fairness:
        p = plot_group_fairness(fairness, os.path.join(out_dir, "group_fairness.png"), dpi=dpi)
        if p:
            figures["group_fairness"] = p
    p = plot_membership_roc(plot_data.get("mia"), os.path.join(out_dir, "membership_roc.png"),
                            plot_data.get("mia_by_group"), plot_data.get("min_group_count", 15), dpi=dpi)  # fmt: skip
    if p:
        figures["membership_roc"] = p
    if noise_tradeoff:
        p = plot_noise_tradeoff(noise_tradeoff, os.path.join(out_dir, "noise_tradeoff.png"), dpi=dpi)
        if p:
            figures["noise_tradeoff"] = p
        p = plot_tradeoff_curves(noise_tradeoff, os.path.join(out_dir, "tradeoff_curves.png"), dpi=dpi)
        if p:
            figures["tradeoff_curves"] = p
    if explanations and explanations.get("status") == "computed":
        for name, key, fn in EXPLAIN_FIGURES:
            try:
                p = fn(explanations.get(key), os.path.join(out_dir, f"{name}.png"), dpi=dpi)
            except Exception as e:  # a diagnostic figure must never stop the report
                log.warning("figure %s failed (%s: %s); the report is written without it", name, type(e).__name__, e)
                p = None
            if p:
                figures[name] = p
    return figures


#: Short titles of the report figures (used for numbered figure headings).
FIGURE_TITLES = {
    "distributions": "Real vs synthetic distribution of every column",
    "correlations": "Correlation structure of the numeric columns",
    "group_fairness": "Per-group outcomes of the downstream models",
    "membership_roc": "Membership-inference attack ROC curves",
    "noise_tradeoff": "Privacy-noise trade-off",
    "tradeoff_curves": "Trade-off curves: utility against privacy and against fairness",
    "explain_utility": "What the downstream models rely on (SHAP)",
    "explain_fairness": "Proxies of the sensitive attribute and the per-column split of the group gap (SHAP)",
    "explain_privacy": "Which training records sit closest to the synthetic data",
    "explain_generator": "Dependence learned by the fitted copula",
}

FIGURE_CAPTIONS = {
    "distributions": (
        "Distribution of every column: synthetic rows (filled) against real held-out rows (solid outline) and, when "
        "available, the real training rows (dashed). Panel titles give the per-column KS (numeric) or TVD "
        "(categorical) distance to the held-out rows when available. A synthetic distribution that follows the "
        "training rows much more closely than the held-out rows can indicate memorisation."
    ),
    "correlations": (
        "Pearson correlations between numeric columns in the real held-out rows and in the synthetic rows, and their "
        "absolute difference (darker = relationship not preserved)."
    ),
    "group_fairness": (
        "Per-group selection, true-positive and false-positive rates on real held-out rows for a model trained on "
        "real data and one trained on synthetic data. Gaps between the bars of one colour across groups are the "
        "fairness gaps reported above."
    ),
    "membership_roc": (
        "Membership-inference attack: each real record is scored by its distance to the closest synthetic record. "
        "A curve on the diagonal means an attacker cannot tell training rows from unseen held-out rows; the higher "
        "the curve, the more the synthetic data reveals who was in the training data. Group curves above the "
        "'all rows' curve mark groups that are more exposed. The right panel shows the low false-positive region. "
        "Attack on this split."
    ),
    "noise_tradeoff": (
        "The same fitted model with its latent bank re-noised at each level (no retraining), evaluated on the same "
        "held-out rows: membership-attack AUC, downstream utility, fairness gaps and fidelity against the noise "
        "multiplier. Dotted lines: the model trained on real data. The dash-dotted line marks the fitted model's own "
        "level."
    ),
    "tradeoff_curves": (
        "The same noise sweep drawn as trade-off curves: the TSTR score of the downstream model against the "
        "membership-attack AUC (left) and against the demographic-parity and equalized-odds gaps (right), one point per "
        "noise multiplier (labelled on the first curve; the equalized-odds curve is dashed), joined in order of the "
        "multiplier. The circled point is the fitted model's own "
        "level. Dotted line (left) and stars (right): the model trained on real data."
    ),
    "explain_utility": (
        "Mean absolute SHAP value of each column for the primary downstream model trained on synthetic rows and the "
        "same learner trained on real rows, both on the same held-out real rows, as a share of each model's total "
        "(one-hot and missing-indicator columns summed into their column)."
    ),
    "explain_fairness": (
        "Left: mean absolute SHAP value of each feature column for a random forest predicting the sensitive "
        "attribute, trained on real or synthetic rows. Right: exact SHAP decomposition of the difference between two "
        "groups in the downstream model's average output on held-out rows; the bars of one colour sum to the total "
        "in the title."
    ),
    "explain_privacy": (
        "Left: share of records whose nearest synthetic record is closer than their nearest real (training) record, "
        "for training records, held-out records and each group of training records. Right: mean absolute SHAP value "
        "of each column for a random-forest surrogate of training records' excess closeness; the surrogate's "
        "out-of-fold R² says how much of it the columns explain. Aggregate results only."
    ),
    "explain_generator": (
        "Left: normal-score correlations of the column pairs whose dependence differs most between the real "
        "training rows and the fitted copula. Right (factor copula): share of each column's variation tied to the "
        "shared factors; the remainder is drawn independently of every other column."
    ),
}


def resolve_figures_option(figures) -> bool:
    """Interpret ``save(figures=...)``: ``True`` (required), ``False`` (off) or ``"auto"`` (if matplotlib exists)."""
    if figures == "auto":
        if matplotlib_available():
            return True
        log.warning(
            "figures skipped: matplotlib is not installed, so the reports are written without figures; "
            'pip install "fairprivsynth[plots]" to get them'
        )
        return False
    if figures and not matplotlib_available():
        raise ImportError('figures=True needs matplotlib: pip install "fairprivsynth[plots]"')
    return bool(figures)
