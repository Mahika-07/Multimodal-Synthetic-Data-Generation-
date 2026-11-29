"""The human-readable report (``experiment_report.md``): the experiment explained in plain English.

Every sentence is generated from the experiment's own results (the :class:`~fairprivsynth.EvaluationReport`, the
fitted synthesizer and the run context); metric explanations come from :mod:`.explanations`, verdicts from
:mod:`.assessment`. Unavailable metrics are shown as ``N/A`` with their reason, never as 0 and never as passed.
"""

from __future__ import annotations

from ..evaluation.registry import METRICS, REPORT_HIDDEN
from .assessment import assess
from .explanations import CONCEPTS, DIAGNOSTICS, FIGURES, compare_with_reference, explain, fmt_num

MODE_TEXT = {
    "none": "Plain generation (no fairness or privacy mechanism)",
    "fairness": "Fairness",
    "privacy": "Privacy",
    "both": "Fairness + privacy",
}
BACKEND_TEXT = {
    "vae": "FairVAE generator (a neural network)",
    "copula": "factor Gaussian copula generator (a statistical model)",
}
SAMPLER_TEXT = {
    "interpolation": "each new row starts from a real training record's internal code and mixes it with the code of "
    "a similar training record, plus a little random variation",
    "jitter": "each new row starts from a real training record's internal code with a little random variation added",
    "gaussian": "each new row starts from a real training record's internal code with a little random variation added",
    "anchor": "each new row is decoded from a real training record's (noised) internal code",
}
LABEL_TEXT = {
    "hybrid": "the label comes from the generator's own prediction, checked against the starting record's label",
    "classifier": "the label is predicted by the generator from the new row",
    "anchor": "the label is copied from the starting record",
}
ANCHOR_TEXT = {
    "balanced": "equally many synthetic rows were created for every combination of label and group, which can change "
    "the proportions compared with the real data",
    "proportional": "synthetic rows keep the real proportions of labels and groups",
}
SENSITIVE_TEXT = {
    "anchor": "each synthetic row copies the group of the real record it started from",
    "marginal": "each synthetic row's group is drawn at random in the real group proportions",
    "uniform": "each synthetic row's group is drawn at random with equal chances",
    "label_conditional": "each synthetic row's group is drawn according to its label, following the real data",
}
USEFULNESS_NAMES = {
    "tstr_score": "Accuracy",
    "tstr_f1_macro": "Macro-F1",
    "tstr_roc_auc": "ROC-AUC",
    "tstr_drop": "Accuracy lost (TRTR minus TSTR)",
    "tstr_rmse": "RMSE",
    "tstr_mae": "MAE",
    "tstr_r2": "R²",
}
KIND_TEXT = {
    "continuous": "Numerical",
    "categorical": "Categorical",
    "ordinal": "Ordinal (ordered categories)",
}
DTYPE_TEXT = {"int64": "whole numbers", "float64": "decimal numbers", "bool": "yes/no (boolean)", "str": "text",
              "object": "text"}  # fmt: skip


def _table(header: list, rows: list) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def _metric_block(key: str, value, reference=None, status: str | None = None, extra: str = "") -> list:
    """Plain-English explanation of one metric with its actual value (bulleted)."""
    e = explain(key)
    lines = [f"**{e.display_name}** (`{key}`): **{fmt_num(value, 4)}**", ""]
    lines.append(f"- What it measures: {e.plain}")
    lines.append(f"- Direction: {e.preferred}")
    if value is None:
        lines.append(f"- Result: not available{(': ' + extra) if extra else ''}.")
    else:
        cmp = compare_with_reference(key, value, reference)
        lines.append(f"- Compared with: {e.baseline}" + (f" {cmp}" if cmp else ""))
        if extra:
            lines.append(f"- {extra}")
    if status and status != "no threshold":
        lines.append(f"- Your threshold: {status}.")
    lines.append(f"- Keep in mind: {e.limits}")
    return lines + [""]


class ExperimentReportBuilder:
    """Builds ``experiment_report.md``.

    Args:
        report: The :class:`~fairprivsynth.EvaluationReport` of the run, or ``None`` for a sampling run without real
            data (then only synthetic-only checks are reported).
        context: :class:`~fairprivsynth.reporting.outputs.RunContext` with name, date, files, figures and run kind.
    """

    def __init__(self, report, context):
        self.r, self.c = report, context
        self.verdicts = assess(report) if report is not None else {}

    # ------------------------------------------------------------------ helpers
    def _thr(self, key: str):
        for a in self.r.acceptance:
            if a["metric"] == key:
                return a
        return None

    def _status(self, key: str) -> str | None:
        a = self._thr(key)
        if a is None:
            return None
        op = ">=" if a["op"] == "min" else "<="
        return f"{op} {fmt_num(a['threshold'], 4)} → **{a['status']}**"

    def _unavail(self, key: str) -> str:
        return self.r.unavailable.get(key, "") if self.r is not None else ""

    # ------------------------------------------------------------------ sections
    def build(self) -> str:
        c = self.c
        title = "Experiment report" if c.kind == "training" else "Sampling report"
        L = [f"# {title}: {c.name}", ""]
        if c.kind == "sampling":
            L += [
                f"> This run generated new records from an **already trained model** (`{c.model_dir}`), without "
                "training it again. The model's training details below come from the saved model."
                + (" No real records were supplied, so only checks that need the synthetic records alone are "
                   "reported." if self.r is None else
                   " The evaluation uses the real records you supplied, which must not have been used for training."
                   + (" The original training records were supplied as well, so the privacy attacks were run."
                      if self.r.metrics.get("mia_auc") is not None else
                      " The privacy attacks need the original training records, which a saved model does not "
                      "contain, so they are not available.")),
                "",
            ]  # fmt: skip
        explained = self.r is not None and (self.r.explanations or {}).get("status") == "computed"
        sections = [
            ("Experiment overview", self.overview()),
            ("Understanding your dataset", self.dataset()),
            ("Understanding the generation process", self.generation()),
            ("Data quality and similarity", self.similarity()),
            ("Usefulness of synthetic data", self.usefulness()),
            ("Fairness evaluation", self.fairness()),
            ("Privacy evaluation", self.privacy()),
            *([("Why these results: explanations", self.explanations())] if explained else []),
            ("Understanding the visualizations", self.visualizations()),
            ("Acceptance criteria and overall assessment", self.acceptance()),
            (
                "Confidence intervals and variability",
                self.intervals()
                + (
                    ["", "### Results across cross-validation folds", ""] + self.cross_validation()
                    if c.cv_report is not None
                    else []
                ),
            ),
            ("Conclusion and recommendations", self.conclusion()),
            ("Generated files", self.files()),
        ]
        for letter, (t, body) in zip("ABCDEFGHIJKLMNOP", sections):
            L += [f"## {letter}. {t}", ""] + body + [""]
        return "\n".join(L).rstrip() + "\n"

    def explanations(self) -> list:
        """Plain-English summary of ``report.explanations`` (SHAP and model-structure explanations)."""
        e = self.r.explanations
        s = self.c.synth_info
        L = ["This section explains *why* the results above look the way they do. It uses SHAP, a standard method "
             "that splits a model's prediction into the part each column contributes. It describes the prediction "
             "models trained for this evaluation (and, for privacy, a helper model), not the generator itself; the "
             "last part looks inside the generator directly. Like every result in this report, it comes from one "
             "split of the data.", ""]  # fmt: skip
        ok = lambda p: isinstance(p, dict) and p.get("status") == "computed"
        u = e.get("utility")
        L += ["### What the prediction models rely on", ""]
        if not ok(u):
            L += [f"Not available: {(u or {}).get('reason', 'not computed')}.", ""]
        else:
            cols = u["columns"][:8]
            if "real_share" in cols[0]:
                L += _table(["Column", "Share of importance: model trained on real data",
                             "Share of importance: model trained on synthetic data"],
                            [[f"`{c['column']}`", f"{100 * c['real_share']:.0f}%", f"{100 * c['synthetic_share']:.0f}%"]
                             for c in cols])  # fmt: skip
                rho, ov = u.get("rank_correlation"), u.get("top5_overlap")
                sim = ("very similar" if (rho or 0) >= 0.8 else "similar" if (rho or 0) >= 0.5 else
                       "noticeably different")  # fmt: skip
                L += ["", f"**In this experiment:** the two models' rankings of the columns are {sim} (rank correlation "
                      f"{fmt_num(rho, 2)}; {ov} of the 5 most important columns are the same)."]  # fmt: skip
                weak, strong = u.get("weaker_in_synthetic") or [], u.get("stronger_in_synthetic") or []
                if weak:
                    L.append(f"Columns that matter for the real-data model but much less for the synthetic-data model: "
                             f"{', '.join(f'`{c}`' for c in weak)}. Their link with `{s['label']}` is weaker in the "
                             "synthetic data.")  # fmt: skip
                if strong:
                    L.append(f"Columns the synthetic-data model leans on much more than the real-data model: "
                             f"{', '.join(f'`{c}`' for c in strong)}.")  # fmt: skip
                if not weak and not strong:
                    L.append("None of the most important columns lost or gained more than half of its share.")
            else:
                L += _table(["Column", "Importance (model trained on synthetic data)"],
                            [[f"`{c['column']}`", fmt_num(c["synthetic"])] for c in cols])  # fmt: skip
            L += ["", "**Keep in mind:** importance shows what a model uses, not cause and effect.", ""]
        f = e.get("fairness") or {}
        p, g = f.get("proxies"), f.get("gap")
        sens = s.get("sensitive")
        L += ["### Where the differences between groups come from", ""]
        if ok(p):
            ba = p["balanced_accuracy_on_holdout"]
            L += [f"**Proxies.** Some columns can give away a record's `{sens}` group even when `{sens}` itself is "
                  "hidden; a model can then treat groups differently through them. A model that guesses the group "
                  f"from the other columns has a balanced accuracy of {fmt_num(ba.get('real'), 2)} when trained on "
                  f"real data and {fmt_num(ba.get('synthetic'), 2)} when trained on synthetic data "
                  f"({fmt_num(p['chance_level'], 2)} is pure guessing)."
                  + (" The other columns barely reveal the group, so the ranking below is weak."
                     if max(v for v in ba.values() if v is not None) < p["chance_level"] + 0.05 else ""),
                  ""]  # fmt: skip
            keys = [k for k in ("real", "synthetic") if k in p["columns"][0]]
            L += _table(["Column"] + [f"How much it reveals the group ({k} data)" for k in keys],
                        [[f"`{c['column']}`"] + [fmt_num(c[k]) for k in keys] for c in p["columns"][:6]])  # fmt: skip
            weak = p.get("weaker_in_synthetic") or []
            L += [
                "",
                (
                    f"Proxies that are much weaker in the synthetic data: {', '.join(f'`{c}`' for c in weak)}."
                    if weak
                    else "None of the strongest proxies is much weaker in the synthetic data."
                ),
                "",
            ]
        elif p:
            L += [f"Proxies: not available ({p.get('reason', 'not computed')}).", ""]
        if ok(g) and g["comparisons"]:
            for c in g["comparisons"]:
                keys = list(c["total"])
                unit = ("in units of the target's spread" if "spread" in g["decomposes"] else
                        "as a predicted probability, where 0.05 means 5 percentage points" if "probability" in
                        g["decomposes"] else "in log-odds")  # fmt: skip
                tot = " and ".join(f"{fmt_num(c['total'][k])} for the model trained on {k} data" for k in keys)
                L += [f"**Split of the gap.** For `{c['group']}` compared with `{c['reference']}`, the average "
                      f"prediction differs by {tot} ({unit}; negative means lower for `{c['group']}`). The table "
                      "splits this difference exactly into the part each column contributes; the parts add up to the "
                      "total.", ""]  # fmt: skip
                L += _table(
                    ["Column"] + [f"Contribution (model trained on {k} data)" for k in keys],
                    [[f"`{r['column']}`"] + [f"{r[k]:+.3f}" for k in keys] for r in c["columns"][:6]],
                )
                L.append("")
            L += ["**Keep in mind:** a column that contributes to a gap is not necessarily unfair; groups can differ "
                  "for legitimate reasons. With small groups these splits are noisy.", ""]  # fmt: skip
        elif g:
            L += [f"Split of the gap: not available ({g.get('reason', 'not computed')}).", ""]
        pv = e.get("privacy")
        L += ["### Which records sit closest to the synthetic data", ""]
        if not ok(pv):
            L += [f"Not available: {(pv or {}).get('reason', 'not computed')}.", ""]
        else:
            m_, n_ = pv["share_closer_to_synthetic_members"], pv.get("share_closer_to_synthetic_nonmembers")
            L.append(f"For {100 * m_:.0f}% of the training records, the closest record is a synthetic one rather than "
                     "another real one.")  # fmt: skip
            if n_ is not None:
                lo, hi = pv["share_difference_ci95"]
                L[-1] += (f" For records the generator never saw, it is {100 * n_:.0f}% (difference "
                          f"{100 * (m_ - n_):+.0f} percentage points, 95% interval {100 * lo:+.0f} to {100 * hi:+.0f}). "
                          + ("Training records are clearly closer to the synthetic data than unseen records: the "
                             "synthetic data sit nearer the people they were trained on than chance would explain. "
                             "This can be an early sign of memorisation, even when the membership attack above cannot "
                             "tell members apart." if pv["members_closer_than_nonmembers"] else
                             "The difference is within what chance can explain, so there is no clear sign here that "
                             "the synthetic data sit closer to the training records than to unseen ones."))  # fmt: skip
            grp = pv.get("by_group") or {}
            if len(grp) >= 2:
                L.append("By group: " + "; ".join(f"`{k}` {100 * v['share_closer']:.0f}%" for k, v in grp.items())
                         + ".")  # fmt: skip
            L.append("")
            sg = pv.get("surrogate") or {}
            if pv.get("columns"):
                if pv.get("explained"):
                    L += [f"The columns explain part of how close a training record is to the synthetic data "
                          f"(R² {fmt_num(sg.get('out_of_fold_r2'), 2)}). The most influential:", ""]  # fmt: skip
                    L += _table(["Column", "Influence", "Pattern"],
                                [[f"`{c['column']}`", fmt_num(c["importance"]), c["direction"] or ""]
                                 for c in pv["columns"][:6]])  # fmt: skip
                    L.append("")
                else:
                    L += [f"How close a training record is to the synthetic data is not tied to any particular column "
                          f"(R² {fmt_num(sg.get('out_of_fold_r2'), 2)}, near 0): no kind of record stands out as "
                          "more exposed.", ""]  # fmt: skip
            L += ["**Keep in mind:** being close to a synthetic record is not the same as being identifiable. Only "
                  "totals are reported here, never individual records.", ""]  # fmt: skip
        gen = e.get("generator")
        if ok(gen):
            L += ["### What the generator learned", ""]
            L.append(f"The generator (a Gaussian copula) uses {gen['n_factors']} factors"
                     + (" for its columns, enough to represent every relationship between them." if gen["full_rank"]
                        else f" to link its {gen['n_dimensions']} columns; each column's remaining variation is drawn "
                        "independently of the others.")
                     + f" On average its column-to-column relationships differ from the real training data by "
                     f"{fmt_num(gen['mean_abs_dependence_difference'], 2)} (on a correlation scale from -1 to 1). The "
                     "pairs it changed most:")  # fmt: skip
            L += [""] + _table(["Columns", "Real data", "Generator"],
                               [[f"`{q['a']}` and `{q['b']}`", f"{q['real']:+.2f}", f"{q['model']:+.2f}"]
                                for q in gen["pairs"][:6]])  # fmt: skip
            if not gen["full_rank"]:
                low = [c for c in gen["columns"] if c["shared_share"] < 0.5][:6]
                if low:
                    L += ["", "Columns the generator links least to the others (share of their variation that depends "
                          "on other columns): " + ", ".join(f"`{c['column']}` {100 * c['shared_share']:.0f}%"
                                                            for c in low) + "."]  # fmt: skip
            if gen.get("target_note"):
                L += ["", f"`{s['label']}` is not part of this view: in the released records it is predicted by a "
                      "separate model."]  # fmt: skip
            L += [
                "",
                "**Keep in mind:** relationships can change because of the number of factors, the fairness "
                "training and the privacy noise; this view shows what changed, not which of these caused it.",
                "",
            ]
        return L

    def overview(self) -> list:
        c, s = self.c, self.c.synth_info
        fi, ex = s["fit_info"], s["exclusions"] or {}
        n_orig = ex.get("n_rows_in", fi.get("n_input"))
        n_cols = len(s["schema"]) + len(ex.get("columns_dropped") or {})
        rows = [
            ["Experiment name", c.name],
            ["Dataset", s["dataset"]],
            ["Date and time", c.created],
            ["Generation backend", BACKEND_TEXT.get(s["backend"], s["backend"])],
            ["Operating mode", MODE_TEXT.get(s["mode"], s["mode"])],
            ["Original records", fmt_num(n_orig, 0)],
            ["Synthetic records generated", fmt_num(c.n_synthetic, 0)],
            ["Records used to train the generator", fmt_num(fi.get("n_train"), 0)],
            ["Records used to choose the final model (validation)", fmt_num(fi.get("n_validation"), 0)],
            ["Records reserved for evaluation", fmt_num(fi.get("n_holdout"), 0) if c.kind == "training" else
             (fmt_num(self.r.meta.get("n_holdout"), 0) + " (supplied for this run)" if self.r else "none")],
            ["Columns", fmt_num(n_cols, 0)],
            ["Execution status", c.status],
        ]  # fmt: skip
        L = _table(["Item", "Value"], rows) + [""]
        mech = []
        if s["fairness_enabled"]:
            mech.append(f"to reduce differences in outcomes between the groups of `{s['sensitive']}`")
        if s["privacy_enabled"]:
            mech.append("to reduce the risk of revealing information about individual records")
        verb = "generated" if c.kind == "training" else "generated, from a previously trained model,"
        L.append(
            f"Your experiment {verb} {fmt_num(c.n_synthetic, 0)} artificial records using FairPrivSynth and the "
            f"{BACKEND_TEXT.get(s['backend'], s['backend'])}. These records were created to resemble the "
            f"{fmt_num(n_orig, 0)} original records and to preserve their statistical properties and usefulness"
            + (", while attempting " + " and ".join(mech) if mech else "")
            + ". None of the synthetic rows is meant to be a copy of a real record."
        )
        return L

    def dataset(self) -> list:
        s = self.c.synth_info
        sch, ex = s["schema"], s["exclusions"] or {}
        desc, miss = self.c.column_descriptions or {}, self.c.missing_counts or {}
        rows = []
        for col, info in sch.items():
            kind, role = info.get("kind") or "", info.get("role")
            if role == "excluded":  # dropped before training: no kind, dtype or missing fraction
                why = str(info.get("note") or "dropped before training")
                rows.append([f"`{col}`", "Not used (dropped)", "-", f"{miss[col]:,}" if col in miss else "-",
                             desc.get(col) or why[:1].upper() + why[1:]])  # fmt: skip
                continue
            if role == "label":
                role_t = "Target (the column a model would predict)"
                cats = s.get("label_categories")
                kind_t = (f"Categorical target with values {', '.join(map(str, cats))}" if cats else
                          "Numerical target")  # fmt: skip
            elif role == "sensitive":
                role_t, kind_t = "Sensitive attribute (groups compared for fairness)", "Categorical"
            else:
                kind_t = "Boolean (yes/no)" if info.get("dtype") == "bool" else KIND_TEXT.get(kind, kind)
                role_t = f"Feature ({kind_t.split(' (')[0].lower()})"
            dtype = DTYPE_TEXT.get(str(info.get("dtype")), info.get("dtype")) or (
                "categories" if role == "sensitive" or s.get("label_categories") else "numbers"
            )
            if col in miss:
                m = f"{miss[col]:,}"
            else:
                m = f"{100 * (info.get('missing_frac') or 0):.1f}% of training rows"
            note = (info.get("note") or "").replace("[", "").replace("]", "").replace("'", "")
            note = note.replace("missing-indicator", "has missing values")
            d = desc.get(col) or "; ".join(x for x in [kind_t, note] if x)
            rows.append([f"`{col}`", role_t, dtype, m, d])
        L = _table(["Column", "Role", "Data type", "Missing values", "Description"], rows)
        L += ["", "Descriptions come from the dataset's metadata when it was provided; otherwise they only restate the "
              "column type and the range or categories found in the data."] if not desc else [""]  # fmt: skip
        label, sens = s["label"], s["sensitive"]
        L.append("")
        if label:
            pos = f" The positive outcome is `{s['positive_label']}`." if s.get("positive_label") else ""
            L.append(f"**Target:** `{label}` is the column a prediction model learns to predict ({s['target_type']}). "
                     f"It is used to measure how useful the synthetic data are for prediction.{pos}")  # fmt: skip
        else:
            L.append("**Target:** none. Usefulness for prediction and most fairness measures cannot be computed.")
        L.append("")
        if sens:
            groups = (sch.get(sens) or {}).get("note", "").replace("[", "").replace("]", "").replace("'", "")
            L.append(f"**Sensitive attribute:** `{sens}` ({groups}). " + CONCEPTS["sensitive_attribute"])
        else:
            L.append("**Sensitive attribute:** none. Fairness cannot be measured.")
        L += ["", "**Dataset dimensions**", ""]
        dropped = ex.get("rows_dropped") or {}
        cols_dropped = ex.get("columns_dropped") or {}
        L += [
            f"- Original dataset: {fmt_num(ex.get('n_rows_in'), 0)} rows × "
            f"{len(sch) + len(cols_dropped)} columns.",
            f"- Rows used: {fmt_num(ex.get('n_rows_used'), 0)}; rows dropped: "
            + (", ".join(f"{v} ({k})" for k, v in dropped.items()) if dropped else "none") + ".",
            "- Columns dropped: " + (", ".join(f"`{k}` ({v})" for k, v in cols_dropped.items())
                                     if cols_dropped else "none") + ".",
            "- Constant columns (the same value in every row, kept as-is): "
            + (", ".join(f"`{x}`" for x in ex.get("constant_columns") or []) or "none") + ".",
        ]  # fmt: skip
        md = (s.get("profile") or {}).get("missing") or {}
        if md:
            L.append(
                f"- Missing values: {100 * md.get('overall_frac', 0):.1f}% of all training cells; "
                f"{100 * md.get('rows_with_any_missing_frac', 0):.1f}% of training rows have at least one missing "
                "value. The generator learns where values tend to be missing."
            )
        return L

    def generation(self) -> list:
        s = self.c.synth_info
        h, eff = s["history"], s["effective"]
        L = ["**How the generator learned**", ""]
        if s["backend"] == "copula":
            L.append(
                "A statistical model (factor Gaussian copula) learned how the values of each column are distributed "
                "and how the columns move together. New rows are drawn with the same patterns. The target column is "
                "predicted from the other columns of each new row by a separate gradient-boosting model."
            )
        else:
            L.append(
                "A neural network (a variational autoencoder) learned to compress each training record into a short "
                "internal code and to rebuild the record from that code. New rows are created from these codes and "
                "turned back into table rows."
            )
        if h.get("epochs_run") is not None:
            es = (f" Training stopped early at round {h['early_stopped_at']} because the model had stopped "
                  "improving." if h.get("early_stopped_at") is not None else "")  # fmt: skip
            L.append(
                f"Training ran for {h['epochs_run']} rounds (epochs) over the training records. The model from "
                f"round {h.get('best_epoch')} was kept, because it fitted the validation records best.{es}"
            )
        L += ["", "**Fairness mechanisms**", ""]
        act = h.get("fairness_activity") or {}
        if not s["fairness_enabled"]:
            L.append("Not configured: this mode does not use the fairness training penalties.")
        else:
            st, share = act.get("status"), act.get("share")
            L.append(CONCEPTS["fairness_activity"])
            L.append("")
            if st == "full":
                L.append("They were configured and **fully active** in the kept model "
                         f"({100 * share:.0f}% of their configured strength).")  # fmt: skip
            elif st == "partial":
                L.append(
                    "The fairness mechanisms were enabled in the configuration, but the selected model checkpoint "
                    f"(round {act.get('best_epoch')}) retained only {100 * share:.0f}% of their configured strength. "
                    "This means the intended fairness training was only **partially active** in the final model."
                )
            elif st == "inactive":
                L.append(
                    "The fairness mechanisms were enabled in the configuration, but the selected model checkpoint "
                    f"(round {act.get('best_epoch')}) was saved before they had any real effect "
                    f"({100 * (share or 0):.0f}% of their configured strength). They were effectively **inactive**."
                )
            elif st == "off":
                L.append("They were switched on, but with zero strength, so they had no effect.")
            else:
                L.append("Their activity in the kept model was not recorded (for example for older saved models).")
        L += ["", "**Privacy mechanisms**", ""]
        if s["privacy_enabled"]:
            np_ = s.get("noise_params") or {}
            L.append(CONCEPTS["latent_noise"] + (
                f" It was applied once, after training, with noise level {fmt_num(np_.get('target_sigma'))} "
                f"(`target_sigma`), based on each record's {np_.get('k')} nearest neighbours."
                if np_ else " It was applied once, after training."))  # fmt: skip
            pv = eff.get("privacy", {})
            if pv.get("group_calibration") not in (None, "none"):
                L.append(f"The noise was scaled separately for each group (`group_calibration="
                         f"{pv['group_calibration']}`) so that no group is more exposed than the others.")  # fmt: skip
        else:
            L.append("Not configured: no privacy noise was added. The privacy evaluation below still measures the "
                     "risk.")  # fmt: skip
        L += ["", "**How synthetic rows were created**", ""]
        g, rg = eff.get("generation", {}), s.get("resolved_generation") or {}
        sampler, lab = rg.get("sampler", g.get("sampler")), rg.get("label_strategy", g.get("label_strategy"))
        if s["backend"] != "copula":
            L.append(f"- Sampling (`{sampler}`): {SAMPLER_TEXT.get(sampler, sampler)}.")
            if s["label"]:
                L.append(f"- Labels (`{lab}`): {LABEL_TEXT.get(lab, lab)}.")
        else:
            L.append(f"- Sampling (`{sampler}`): new rows are drawn from the copula around the codes of training "
                     "records; labels come from the gradient-boosting model.")  # fmt: skip
        if s["label"] and s["sensitive"]:
            L.append(f"- Group and label mix (`{g.get('anchor_strategy')}`): "
                     f"{ANCHOR_TEXT.get(g.get('anchor_strategy'), '')}.")  # fmt: skip
            L.append(f"- Group of each row (`{g.get('sensitive_strategy')}`): "
                     f"{SENSITIVE_TEXT.get(g.get('sensitive_strategy'), '')}.")  # fmt: skip
        L += ["", "**Steps applied after generation**", ""]
        post = []
        if g.get("label_repair") not in (None, "none") and s.get("label_repair_fitted"):
            post.append(f"Label debiasing (`label_repair={g['label_repair']}`, strength "
                        f"{g.get('label_repair_strength')}): some synthetic labels were adjusted so that they depend "
                        "less on the group and on columns that reveal it.")  # fmt: skip
        elif g.get("label_repair") not in (None, "none"):
            post.append("Label debiasing was configured but not fitted (it needs a yes/no label and a sensitive "
                        "attribute), so it was not applied.")  # fmt: skip
        if g.get("marginal_calibration"):
            post.append("Column calibration: numeric columns were adjusted to follow the real spread of values.")
        if g.get("enforce_domain", True):
            post.append("Range check: values are kept inside the ranges and categories seen in the training data.")
        L += [f"- {p}" for p in post] or ["- None."]
        return L

    def similarity(self) -> list:
        if self.r is None:
            return self._synthetic_only_checks()
        m = self.r.metrics
        L = [
            "These measures compare the synthetic records with real records that were set aside and never shown to "
            "the generator. " + CONCEPTS["fidelity_scope"],
            "",
        ]
        for k in ("mean_ks", "max_ks", "mean_tvd", "correlation_difference"):
            if k in m:
                L += _metric_block(k, m.get(k), None, self._status(k), self._unavail(k))
        sc = self.r.fidelity.get("sensitive_consistency") or {}
        if "sensitive_consistency" in m:
            L += _metric_block("sensitive_consistency", m.get("sensitive_consistency"), sc.get("real_holdout"),
                               self._status("sensitive_consistency"), self._unavail("sensitive_consistency"))  # fmt: skip
        ks, cat = self.r.fidelity.get("ks_statistics") or {}, self.r.fidelity.get("categorical") or {}
        if ks or cat:
            L += ["**Per-column results**", "",
                  "Smaller numbers mean the column was reproduced more closely. KS is used for number columns, TVD "
                  "for category columns.", ""]  # fmt: skip
            rows = [[f"`{c}`", "KS", fmt_num(v, 4)] for c, v in ks.items()]
            rows += [[f"`{c}`", "TVD", fmt_num(v.get("tvd"), 4)] for c, v in cat.items()]
            L += _table(["Column", "Measure", "Value"], rows)
            worst = sorted([(v, c) for c, v in ks.items() if v is not None] +
                           [(v.get("tvd"), c) for c, v in cat.items() if v.get("tvd") is not None], reverse=True)  # fmt: skip
            if worst:
                L += ["", f"The least closely reproduced column is `{worst[0][1]}` ({fmt_num(worst[0][0], 4)})."]
        return L

    def _synthetic_only_checks(self) -> list:
        v = self.c.synthetic_checks or {}
        L = ["No real records were supplied for this run, so the synthetic records cannot be compared with real "
             "records.", ""]  # fmt: skip
        dist = v.get("distributions") or {}
        for col, shares in dist.items():
            L += [f"Share of each value of `{col}` in the synthetic records: "
                  + ", ".join(f"{k}: {100 * x:.1f}%" for k, x in shares.items()) + ".", ""]  # fmt: skip
        L.append("To compare with real data, run `sample_from_saved_model(..., real_data=df)` with real records that "
                 "were not used for training.")  # fmt: skip
        return L

    def _not_evaluated(self) -> list:
        return ["Not evaluated: no real records were supplied for this sampling run, so this cannot be measured. "
                "The training experiment's report describes the model's evaluation."]  # fmt: skip

    def usefulness(self) -> list:
        if self.r is None:
            return self._not_evaluated()
        m, ref = self.r.metrics, self.r.reference
        u = self.r.utility
        if u.get("status") == "not_applicable" or not any(k in m for k in ("tstr_score", "tstr_rmse")):
            return [f"Not evaluated: {u.get('reason') or 'the dataset has no target column.'}"]
        L = [CONCEPTS["tstr"], "", CONCEPTS["trtr"], ""]
        keys = (("tstr_score", "tstr_f1_macro", "tstr_roc_auc", "tstr_drop") if "tstr_score" in m
                else ("tstr_rmse", "tstr_mae", "tstr_r2"))  # fmt: skip
        rows = []
        for k in keys:
            e = explain(k)
            r_ = ref.get(k) if k != "tstr_drop" else None
            name = USEFULNESS_NAMES.get(k, e.display_name)
            rows.append([name, fmt_num(m.get(k), 4), fmt_num(r_, 4) if k != "tstr_drop" else "—",
                         self._status(k) or "no threshold"])  # fmt: skip
        L += _table(["Measure", "Trained on synthetic data", "Trained on real data", "Your threshold"], rows) + [""]
        for k in keys:
            L += _metric_block(k, m.get(k), ref.get(k) if k != "tstr_drop" else None, None, self._unavail(k))
        v = self.verdicts["usefulness"]
        L.append(f"**In short:** {v.verdict}. {v.detail}")
        inc = (u.get("protocol") or {}).get("sensitive_attribute_as_feature")
        if inc is not None:
            L += ["", f"The sensitive attribute was {'' if inc else 'not '}given to these prediction models as an input "
                  "(same for both models)."]  # fmt: skip
        return L

    def fairness(self) -> list:
        if self.r is None:
            return self._not_evaluated()
        f = self.r.fairness
        if f.get("status") == "not_applicable" or not self.r.meta.get("sensitive"):
            return [f"Not evaluated: {f.get('reason') or 'no sensitive attribute was given.'}"]
        m, ref = self.r.metrics, self.r.reference
        L = [
            "Fairness is measured in two ways. **Model-level** measures train a prediction model on the synthetic "
            "data, apply it to the real held-out records and compare its results between groups; the reference is "
            "the same model trained on real data. **Data-level** measures look at the synthetic table directly; the "
            "reference is the real held-out table. Different measures capture different kinds of disparity, so they "
            "can move in different directions.",
            "",
        ]
        keys = [k for k in METRICS if METRICS[k]["family"] == "fairness" and k in m and k not in REPORT_HIDDEN]
        rows = []
        for k in keys:
            e = explain(k)
            ch = compare_with_reference(k, m.get(k), ref.get(k))
            change = "—"
            if ch and "smaller" in ch:
                change = "decreased"
            elif ch and "larger" in ch:
                change = "increased"
            elif ch and "equals" in ch:
                change = "unchanged"
            rows.append([e.display_name, fmt_num(m.get(k), 4), fmt_num(ref.get(k), 4), change,
                         self._status(k) or "no threshold"])  # fmt: skip
        L += _table(["Measure", "Synthetic", "Real-data reference", "Disparity", "Your threshold"], rows) + [""]
        for k in keys:
            L += _metric_block(k, m.get(k), ref.get(k), None, self._unavail(k))
        prim = (self.r.utility.get("primary") or {}).get("classifier")
        cl = ((f.get("classifier_level") or {}).get(prim) or {}) if prim else {}
        for which, title in (
            ("tstr", "model trained on synthetic data"),
            ("trtr_reference", "model trained on real data"),
        ):
            sg = (cl.get(which) or {}).get("per_group") or {}
            if sg:
                L += [f"**Results per group, {title}** (tested on the real held-out records)", ""]
                L += _table(["Group", "Records", "Truly positive", "Selection rate", "True-positive rate",
                             "False-positive rate", "Accuracy"],
                            [[g, s["n"], s["n_positive"], fmt_num(s["selection_rate"]), fmt_num(s["tpr"]),
                              fmt_num(s["fpr"]), fmt_num(s["accuracy"])] for g, s in sg.items()]) + [""]  # fmt: skip
        if cl:
            L += ["*Selection rate* is how often a group receives the positive prediction. The *true-positive rate* "
                  "is how often truly positive records are recognised, and the *false-positive rate* how often truly "
                  "negative records are wrongly predicted positive. *Truly positive* counts the records whose real "
                  "label is positive.", ""]  # fmt: skip
        v = self.verdicts["fairness"]
        L += [f"**In short:** {v.verdict}. {v.detail}", "", CONCEPTS["fairness_tradeoff"]]
        return L

    def privacy(self) -> list:
        if self.r is None or self.r.metrics.get("mia_auc") is None and "mia_auc" in self.r.unavailable:
            reason = (self.r.unavailable.get("mia_auc") if self.r is not None else None) or (
                "the attacks compare the original training records with unseen records, and a saved model does not "
                "contain the training records"
            )
            return [f"Not evaluated: {reason}.", "", CONCEPTS["empirical_privacy"]]
        m = self.r.metrics
        emp = self.r.privacy.get("empirical") or {}
        mia = emp.get("membership_inference") or {}
        aia = emp.get("attribute_inference_sensitive") or {}
        L = ["Privacy is assessed by attacking the synthetic data. Members are the real records used to train the "
             "generator; non-members are the real held-out records it never saw.", ""]  # fmt: skip
        L += ["### Membership inference attack", "",
              "Membership inference tests whether an attacker can determine whether a particular record was included "
              "in the original dataset used to train the generator. An AUC of 0.5 represents random guessing. Higher "
              "values indicate that the attack can distinguish training records from unseen records more "
              "successfully. A value closer to 0.5 generally indicates less attack success in this evaluation.", ""]  # fmt: skip
        ci = mia.get("auc_ci95")
        extra = (f"Based on {mia.get('n_members')} members and {mia.get('n_nonmembers')} non-members; 95% interval "
                 f"{fmt_num(ci[0])} to {fmt_num(ci[1])}, "
                 + ("which excludes 0.5: the attack did better than guessing." if mia.get("significant_above_chance")
                    else "which includes 0.5: the attack is not distinguishable from guessing here.")) if ci else ""  # fmt: skip
        L += _metric_block("mia_auc", m.get("mia_auc"), None, self._status("mia_auc"), extra)
        L += _metric_block("mia_advantage", m.get("mia_advantage"), None, self._status("mia_advantage"),
                           f"Calculated as max(0, 2 × {fmt_num(m.get('mia_auc'))} − 1) = "
                           f"{fmt_num(m.get('mia_advantage'))}." if m.get("mia_auc") is not None else "")  # fmt: skip
        L += _metric_block("mia_auc_deviation", m.get("mia_auc_deviation"), None, self._status("mia_auc_deviation"))
        if "mia_auc_group_gap" in m:
            bg = emp.get("membership_inference_by_group") or {}
            per = bg.get("per_group") or {}
            extra = ""
            if per:
                extra = "Per group: " + "; ".join(
                    f"{g} AUC {fmt_num(x.get('auc'))}" for g, x in per.items()) + (
                    f". Most exposed group: {bg['most_exposed_group']}." if bg.get("most_exposed_group") else ".")  # fmt: skip
            L += _metric_block("mia_auc_group_gap", m.get("mia_auc_group_gap"), None,
                               self._status("mia_auc_group_gap"), extra or self._unavail("mia_auc_group_gap"))  # fmt: skip
        L += ["### Attribute inference", "",
              "This evaluation examines whether an attacker can infer a sensitive attribute using the released "
              "synthetic dataset. The member gap compares attack performance on records that were used to train the "
              "generator against records that were not used. A larger positive gap means the attacker does "
              "noticeably better on the people whose records trained the generator, which points to information "
              "about specific individuals leaking into the synthetic data.", ""]  # fmt: skip
        if "aia_member_gap" in m:
            gci = aia.get("member_gap_ci95")
            extra = (f"Accuracy on members {fmt_num(aia.get('acc_members'))}, on non-members "
                     f"{fmt_num(aia.get('acc_nonmembers'))}" + (f"; 95% interval {fmt_num(gci[0])} to "
                     f"{fmt_num(gci[1])}" if gci else "") + ".") if aia else self._unavail("aia_member_gap")  # fmt: skip
            L += _metric_block("aia_member_gap", m.get("aia_member_gap"), None, self._status("aia_member_gap"), extra)
            if aia.get("advantage_over_baseline") is not None:
                d = DIAGNOSTICS["aia_advantage_over_baseline"]
                L += [f"**{d['label']}**: **{fmt_num(aia['advantage_over_baseline'], 4)}** (always guessing the most "
                      f"common group would be right {fmt_num(aia.get('majority_baseline'))} of the time). "
                      f"{d['plain']}", ""]  # fmt: skip
        L += ["### Exact copies", "",
              "This metric checks whether any synthetic record is an exact copy of a real training record.", ""]  # fmt: skip
        L += _metric_block("exact_row_match_rate", m.get("exact_row_match_rate"), None,
                           self._status("exact_row_match_rate"))  # fmt: skip
        v = self.verdicts["privacy"]
        L += [f"**In short:** {v.verdict}. {v.detail}"]
        return L

    def visualizations(self) -> list:
        figs = self.c.figures
        if not figs:
            why = ("matplotlib is not installed or figures were switched off" if self.r is not None else
                   "the figures compare synthetic records with real records, and none were supplied")  # fmt: skip
            return [f"No figures were generated ({why})."]
        L = ["Every figure below was generated from this experiment's data. Figures that need data this run does "
             "not have are left out rather than drawn empty.", ""]  # fmt: skip
        for i, (name, rel) in enumerate(figs.items(), start=1):
            f = FIGURES.get(name)
            if f is None:
                continue
            L += [f"### {i}. {f['title']}", "", f"![{f['title']}]({rel})", "", f["plain"], "",
                  f"**How to read it:** {f['how_to_read']}", ""]  # fmt: skip
            obs = self._figure_observation(name)
            if obs:
                L += [f"**In this experiment:** {obs}", ""]
        return L

    def _figure_observation(self, name: str) -> str | None:
        r = self.r
        if r is None:
            return None
        m = r.metrics
        if name == "distributions":
            ks, cat = r.fidelity.get("ks_statistics") or {}, r.fidelity.get("categorical") or {}
            vals = [(v, c) for c, v in ks.items() if v is not None] + [
                (v.get("tvd"), c) for c, v in cat.items() if v.get("tvd") is not None]  # fmt: skip
            if not vals:
                return None
            vals.sort()
            return (f"`{vals[0][1]}` matches most closely ({fmt_num(vals[0][0], 4)}) and `{vals[-1][1]}` least "
                    f"closely ({fmt_num(vals[-1][0], 4)}).")  # fmt: skip
        if name == "correlations" and m.get("correlation_difference") is not None:
            mx = r.fidelity.get("max_correlation_difference")
            return (f"The average difference between the real and synthetic correlations is "
                    f"{fmt_num(m['correlation_difference'])}" + (f"; the largest for a single pair is {fmt_num(mx)}"
                    if mx is not None else "") + ".")  # fmt: skip
        if name == "group_fairness":
            dp, dpr = m.get("demographic_parity_diff"), r.reference.get("demographic_parity_diff")
            if dp is None:
                return None
            return (f"The gap in selection rates between groups is {fmt_num(dp)} for the synthetic-trained model and "
                    f"{fmt_num(dpr)} for the real-trained model.")  # fmt: skip
        if name == "membership_roc" and m.get("mia_auc") is not None:
            return (f"The overall curve has an AUC of {fmt_num(m['mia_auc'])}"
                    + (f" and the group AUCs differ by {fmt_num(m.get('mia_auc_group_gap'))}"
                       if m.get("mia_auc_group_gap") is not None else "") + ".")  # fmt: skip
        if name == "noise_tradeoff" and r.noise_tradeoff and r.noise_tradeoff.get("rows"):
            rows = r.noise_tradeoff["rows"]
            lo, hi = rows[0], rows[-1]
            return (f"From noise level {fmt_num(lo['target_sigma'], 2)} to {fmt_num(hi['target_sigma'], 2)}, the "
                    f"attack AUC goes from {fmt_num(lo.get('mia_auc'))} to {fmt_num(hi.get('mia_auc'))} and the "
                    f"TSTR score from {fmt_num(lo.get('tstr_score'))} to {fmt_num(hi.get('tstr_score'))}.")  # fmt: skip
        if name == "tradeoff_curves" and r.noise_tradeoff and r.noise_tradeoff.get("rows"):
            rows = sorted(r.noise_tradeoff["rows"], key=lambda x: x["target_sigma"])
            lo, hi = rows[0], rows[-1]
            du = None if lo.get("tstr_score") is None or hi.get("tstr_score") is None else (
                hi["tstr_score"] - lo["tstr_score"])  # fmt: skip
            dm = None if lo.get("mia_auc") is None or hi.get("mia_auc") is None else hi["mia_auc"] - lo["mia_auc"]
            dg = None if (lo.get("demographic_parity_diff") is None or hi.get("demographic_parity_diff") is None) else (
                hi["demographic_parity_diff"] - lo["demographic_parity_diff"])  # fmt: skip
            if du is None:
                return None
            parts = [f"Going from the lowest to the highest noise level changes the TSTR score by {du:+.3f}"]
            if dm is not None:
                parts.append(f"the attack AUC by {dm:+.3f}")
            if dg is not None:
                parts.append(f"the demographic-parity gap by {dg:+.3f}")
            return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] + "."
        return None

    def acceptance(self) -> list:
        c = self.c
        L = [f"- **Synthetic data generation:** {'succeeded' if c.n_synthetic else 'failed'} "
             f"({fmt_num(c.n_synthetic, 0)} records).",
             f"- **Evaluation:** {'completed' if self.r is not None else 'not run (no real records supplied)'}."]  # fmt: skip
        if self.r is None:
            return L + ["- **Acceptance criteria:** not evaluated."]
        acc = self.r.acceptance
        if not acc:
            return L + ["- **Acceptance criteria:** none were set, so no pass/fail decision was made. Set thresholds "
                        "with `EvaluationConfig(thresholds={...})` to get one."]  # fmt: skip
        L += [f"- **Acceptance criteria:** **{self.r.acceptance_overall}**", ""]
        rows = []
        for a in acc:
            e = explain(a["metric"]) if a["metric"] in METRICS else None
            op = ">=" if a["op"] == "min" else "<="
            if a.get("reason"):
                why = a["reason"]
            elif a["status"] == "NOT_EVALUATED":
                why = "the metric could not be computed, so the criterion is not met"
            elif a["op"] == "max":
                why = "at or below the maximum" if a["status"] == "PASS" else "above the maximum"
            else:
                why = "at or above the minimum" if a["status"] == "PASS" else "below the minimum"
            rows.append([a["constraint"], e.display_name if e else a["metric"], fmt_num(a["value"], 4),
                         f"{op} {fmt_num(a['threshold'], 4)}", fmt_num(a.get("margin"), 4), f"**{a['status']}**",
                         why])  # fmt: skip
        L += _table(["Constraint", "Metric", "Actual value", "Required value", "Margin", "Result", "Explanation"],
                    rows) + [""]  # fmt: skip

        def _n(a):
            return (
                f"{explain(a['metric']).display_name if a['metric'] in METRICS else a['metric']} (`{a['constraint']}`)"
            )

        failed = [_n(a) for a in acc if a["status"] == "FAIL"]
        ne = [_n(a) for a in acc if a["status"] == "NOT_EVALUATED"]
        if self.r.acceptance_overall == "PASS":
            L.append("The experiment passed because every criterion you set was met.")
        else:
            L.append("The experiment did not pass because "
                     + "; ".join(x for x in [f"{', '.join(failed)} failed" if failed else "",
                                             f"{', '.join(ne)} could not be evaluated" if ne else ""] if x)
                     + ". A metric that is unavailable is never counted as passed.")  # fmt: skip
        L += ["", "The margin is the distance to the required value; a negative margin means the requirement was "
              "missed by that amount."]  # fmt: skip
        return L

    def intervals(self) -> list:
        if self.r is None:
            return ["No intervals: no evaluation was run."]
        ci = self.r.confidence_intervals
        L = [CONCEPTS["confidence_interval"], ""]
        if not ci:
            return L + ["No confidence intervals were computed (bootstrap was switched off with `n_bootstrap=0`, or "
                        "there were no predictions)."]  # fmt: skip
        ec = self.r.configuration.get("evaluation") or {}
        L += [f"- Confidence level: {fmt_num(100 * ec.get('ci_level', 0.95), 0)}%.",
              f"- Bootstrap resamples: {ec.get('n_bootstrap')}. " + CONCEPTS["bootstrap"],
              f"- Records evaluated: {self.r.meta.get('n_holdout')} held-out real records.", ""]  # fmt: skip
        rows = []
        names = {"accuracy": "Accuracy", "f1_macro": "Macro-F1", "roc_auc": "ROC-AUC"}
        for which, title in (("tstr", "model trained on synthetic data"), ("trtr", "model trained on real data")):
            for k, iv in (ci.get(which) or {}).items():
                if isinstance(iv, list) and len(iv) == 2:
                    lab = names.get(k) or (explain(k).display_name if k in METRICS else k)
                    rows.append([f"{lab} ({title})", f"{fmt_num(iv[0])} to {fmt_num(iv[1])}"])
        for k in ("mia_auc", "aia_member_gap"):
            if isinstance(ci.get(k), dict) and ci[k].get("interval"):
                iv = ci[k]["interval"]
                rows.append([explain(k).display_name, f"{fmt_num(iv[0])} to {fmt_num(iv[1])}"])
        L += _table(["Measure", "Range"], rows) + [""]
        L += ["**Included:** variation from the limited number of evaluation records (resampling the held-out "
              "records, or the members and non-members of the attack).", "",
              "**Not included:** variation from training the generator again, from a different random split, or "
              "from a different evaluation model. To see that, repeat the experiment with several seeds or use "
              "cross-validation (`run_experiment(..., cv_folds=5)`)."]  # fmt: skip
        n = self.r.meta.get("n_holdout") or 0
        if n and n < 500:
            L += ["", f"With {n} evaluation records, intervals are wide: differences smaller than the interval width "
                  "should not be treated as real differences."]  # fmt: skip
        return L

    def cross_validation(self) -> list:
        cv = self.c.cv_report
        L = [f"The whole process (training the generator and evaluating it) was repeated {len(cv.folds)} times, "
             "each time holding out a different part of the data. The spread across these repeats shows how much the "
             "results depend on which records were used for training, which the single-run intervals above do not "
             "show.", ""]  # fmt: skip
        rows = []
        for k, st in (cv.aggregate or {}).items():
            if k in METRICS and k not in REPORT_HIDDEN and isinstance(st, dict) and st.get("mean") is not None:
                ref = (cv.aggregate_reference.get(k) or {}).get("mean")
                rows.append([explain(k).display_name, fmt_num(st["mean"], 4), fmt_num(st.get("std"), 4),
                             fmt_num(ref, 4), f"{st.get('n_valid')}/{st.get('n_folds')}"])  # fmt: skip
        L += _table(["Measure", "Average over folds", "Spread (std)", "Real-data reference (average)",
                     "Folds with a value"], rows)  # fmt: skip
        if cv.acceptance:
            L += ["", f"Acceptance judged on the fold averages: **{cv.acceptance_overall}**."]
        L += ["", "The cross-validation report (`cv_report.md`) has every fold's numbers."]
        return L

    def conclusion(self) -> list:
        if self.r is None:
            return [f"{fmt_num(self.c.n_synthetic, 0)} records were generated from the saved model without "
                    "retraining. To measure similarity, usefulness and fairness for these records, supply real records that were "
                    "not used for training (`real_data=`)."]  # fmt: skip
        v, r = self.verdicts, self.r
        L = []
        if r.acceptance:
            L.append(f"Against the configured acceptance thresholds, this synthetic dataset received a "
                     f"**{r.acceptance_overall}** result.")  # fmt: skip
        else:
            L.append("No acceptance thresholds were configured, so there is no overall pass/fail result.")
        L += ["", "| Area | Assessment | Basis |", "|---|---|---|"]
        for a in ("similarity", "usefulness", "fairness", "privacy"):
            L.append(f"| {a.capitalize()} | {v[a].verdict} | {v[a].detail} |")
        L.append("")
        strengths = [f"{a}: {v[a].verdict.lower()}" for a in v if not v[a].concern and v[a].basis != "not_evaluated"
                     and v[a].basis != "measured"]  # fmt: skip
        weaknesses = [f"{a}: {v[a].verdict.lower()}" for a in v if v[a].concern]
        if strengths:
            L += ["**Main strengths:** " + "; ".join(strengths) + ".", ""]
        if weaknesses:
            L += ["**Main weaknesses:** " + "; ".join(weaknesses) + ".", ""]
        L += ["**Recommended next steps:**", ""]
        steps = []
        act = (self.c.synth_info["history"].get("fairness_activity") or {}).get("status")
        if act in ("partial", "inactive"):
            steps.append("The fairness training was not fully active in the kept model. Use the `vae` or `copula` "
                         "preset, or set `fairness.ramp_epochs` with "
                         "`training.early_stopping_start_epoch=\"auto\"`.")  # fmt: skip
        if v["privacy"].concern:
            steps.append("Investigate the privacy result: try a higher noise level (`evaluate(noise_levels=[...])` "
                         "shows the trade-off without retraining) and check the most exposed groups.")  # fmt: skip
        if v["fairness"].concern:
            steps.append("Compare fairness settings (for example the `vae` and `copula` presets, or label debiasing) "
                         "and look at which measures moved.")  # fmt: skip
        if v["usefulness"].concern:
            steps.append("Usefulness is below the real-data model: try more training epochs or the other backend.")
        steps.append("Repeat the experiment with several seeds or with cross-validation before relying on these "
                     "numbers: a single split on a small dataset can change noticeably between runs.")  # fmt: skip
        L += [f"{i}. {s}" for i, s in enumerate(steps, start=1)]
        L += ["", "This conclusion is generated from the measured results of this run and applies to this dataset, "
              "split and seed."]  # fmt: skip
        return L

    def files(self) -> list:
        rows = [[f"`{name}`", purpose] for name, purpose in self.c.files.items()]
        L = _table(["File", "Purpose"], rows)
        L += ["", "The saved model contains information derived from the training data (for example value ranges, "
              "categories and an internal code for every training record). Store and share it as carefully as the "
              "original data. Only load model folders from sources you trust."]  # fmt: skip
        return L


def build_experiment_report(report, context) -> str:
    """Markdown text of ``experiment_report.md`` (see :class:`ExperimentReportBuilder`)."""
    return ExperimentReportBuilder(report, context).build()
