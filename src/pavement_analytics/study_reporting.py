"""Offline comparison of inspection-level deduct targets and their predictors.

This report reads prediction tables, never serialized estimators. Identities stay
in the private CSV exports and are not displayed in the HTML dashboard.
"""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .report_diagnostics import diagnostics_panels
from .report_guide import SIGNED_PREDICTOR_GUIDE, climate_guide, feature_guide, score_guide
from .report_targets import target_catalog, target_dictionary_html, target_labels
from .report_lift import lift_chart, prediction_curves, prediction_values
from .study_modeling import _score, weighted_median
from .report_navigation import picker, render_dashboard
from .report_exploration import exploration_sections
from .security import SafeError, reject_links
from .two_stage import STAGE_PREDICTION_COLUMNS, STAGE_METRIC_COLUMNS
from .model_comparison import (COMPARISON_COLUMNS, FAMILY_COLUMNS,
    PREDICTION_COLUMNS as CANDIDATE_PREDICTION_COLUMNS, IMPORTANCE_COLUMNS as FAMILY_IMPORTANCE_COLUMNS)
from .model_runtime import TIMING_COLUMNS

SUMMARY_COLUMNS = [
    "material", "target", "original_target", "target_dataset", "target_kind", "target_units", "selection_metric",
    "status", "candidate", "cv_mae", "cv_mae_std", "cv_rmse", "cv_rmse_std",
    "holdout_mae", "holdout_rmse", "holdout_r2", "baseline_mae", "baseline_rmse", "baseline_kind",
    "holdout_target_mean", "holdout_target_median",
    "baseline_candidate", "baseline_family", "mae_skill", "rmse_skill",
    "valid_target_rows", "valid_target_groups", "development_rows", "development_groups",
    "holdout_rows", "holdout_groups", "nonzero_fraction", "nonclimate_mae", "nonclimate_rmse",
    "nonclimate_candidate", "climate_added_skill", "climate_added_rmse_skill", "importance_reliable",
    "constant_target_scope", "mostly_zero_target",
    "candidate_family", "candidate_registry_version", "candidate_failure_count", "candidate_unavailable_count", "candidate_ineligible_count",
    "candidate_iterations",
    "comparison_failure_count", "comparison_completed_count",
    "importance_status", "importance_metric",
]
IMPORTANCE_COLUMNS = ["material", "target", "feature", "kind", "is_climate", "metric",
                      "importance_mean", "importance_std", "repeats", "reliable",
                      "baseline_relative_importance"]
PREDICTION_COLUMNS = ["material", "target", "row_id", "group_id", "actual", "prediction",
                      "baseline_prediction", "nonclimate_prediction", "weight"]
LEADER_COLUMNS = ["material", "target", "candidate", "feature_set", "cv_mae", "cv_mae_std",
                  "cv_rmse", "cv_rmse_std", "target_kind", "selection_metric", "baseline_candidate",
                  "cv_wins_vs_baseline", "family", "candidate_status", "error_code",
                  "folds_completed", "selected", "parameters", "cv_iterations", "cv_training",
                  "final_iterations", "final_training", "two_stage_diagnostic", "diagnostic_training"]
SCATTER_LIMIT = 600
SPARSE_NONZERO_THRESHOLD = .05


def _path(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    reject_links(path)
    if root.resolve() not in path.resolve().parents:
        raise SafeError("INVALID_REPORT_PATH")
    return path


def _text(value) -> str:
    return escape(str(value), quote=True)


def _finite(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _number(value, decimals=3) -> str:
    return f"{float(value):,.{decimals}f}" if _finite(value) else "—"


def _percent(value) -> str:
    return f"{100 * float(value):,.1f}%" if _finite(value) else "—"


def _true(value) -> bool:
    return value is True or str(value).lower() in {"true", "1"}


def _target_label(row: dict) -> str:
    original = row.get("display_target") or row.get("original_target")
    return original if isinstance(original, str) and original else str(row.get("target", ""))


def _is_signed_rate(row: dict) -> bool:
    return (row.get("target_kind") == "signed_pci_rate"
            or row.get("target") == "DetRatePerYear"
            or row.get("original_target") == "DetRatePerYear")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    return '<div class="table-wrap"><table><thead><tr>' + ''.join(
        f'<th scope="col">{_text(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{_text(value)}</td>' for value in row) + '</tr>' for row in rows
    ) + '</tbody></table></div>'


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        # Identity tokens such as NA are valid group names, not missing values.
        # A converter preserves them without changing missing numeric metrics.
        return pd.read_csv(path, converters={"group_id": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _holdout_scores(prediction, actual, weights):
    scores = _score(actual, prediction, weights)
    return {"holdout_" + key: value for key, value in scores.items()} | {
        "holdout_target_mean": float(np.average(actual, weights=weights)),
        "holdout_target_median": weighted_median(actual, weights),
    }


def _metrics(row: dict, frame: pd.DataFrame) -> dict:
    """Recompute primary holdout metrics and retain exact scores for the older combined export."""
    needed = {"actual", "prediction", "baseline_prediction", "weight"}
    if frame.empty or not needed <= set(frame):
        return {}
    values = frame[list(needed)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy()).all() or (values.weight <= 0).any():
        raise SafeError("INVALID_STUDY_REPORT_PREDICTIONS")
    expected = row.get("holdout_rows")
    if _finite(expected) and len(frame) != expected:
        return {}
    if "row_id" in frame and (frame.row_id.isna().any() or frame.row_id.duplicated().any()):
        return {}
    actual, pred, weights = values.actual.to_numpy(), values.prediction.to_numpy(), values.weight.to_numpy()
    primary = _holdout_scores(pred, actual, weights)
    row.update(primary, holdout_rows=len(frame))
    if "group_id" in frame:
        row["holdout_groups"] = frame.group_id.nunique()
    observed = {field: primary[field] for field in ("holdout_target_mean", "holdout_target_median")}
    saved = {"holdout": primary}
    for prefix, column in [("baseline", "baseline_prediction"), ("nonclimate", "nonclimate_prediction")]:
        if column not in frame:
            continue
        pred = pd.to_numeric(frame[column], errors="coerce").to_numpy()
        if not np.isfinite(pred).all():
            continue
        scores = _score(actual, pred, weights)
        saved[prefix] = observed | {"holdout_" + key: value for key, value in scores.items()}
        for metric, value in scores.items():
            row[prefix + "_" + metric] = value
        for metric, skill in [("mae", "mae_skill" if prefix == "baseline" else "climate_added_skill"),
                              ("rmse", "rmse_skill" if prefix == "baseline" else "climate_added_rmse_skill")]:
            loss = scores[metric]
            row[skill] = 1 - primary["holdout_" + metric] / loss if loss > 0 else None
    return saved


def _scatter(frame: pd.DataFrame, *, signed_rate: bool = False, individual: bool = False) -> str:
    if frame.empty or not {"actual", "prediction"} <= set(frame):
        return '<p class="empty">No independent holdout predictions available.</p>'
    frame = frame.loc[np.isfinite(frame[["actual", "prediction"]].to_numpy(float)).all(axis=1)]
    if frame.empty:
        return '<p class="empty">No finite holdout predictions available.</p>'
    values = frame[["actual", "prediction"]].to_numpy(float)
    low, high = float(values.min()), float(values.max())
    pad = .06 * (high - low) if high > low else max(1., abs(low) * .1)
    low, high = low - pad, high + pad
    sampled = frame.iloc[np.linspace(0, len(frame) - 1, min(SCATTER_LIMIT, len(frame)), dtype=int)]
    x = lambda v: 72 + (float(v) - low) / (high - low) * 370
    y = lambda v: 276 - (float(v) - low) / (high - low) * 230
    description = 'Actual versus predicted signed PCI rate' if signed_rate else 'Actual versus predicted deduct total'
    chunks = [f'<svg viewBox="0 0 500 330" role="img" aria-label="{description}">',
              '<rect x="72" y="46" width="370" height="230" fill="#f0f5f8"/>']
    for value in np.linspace(low, high, 5):
        px, py = x(value), y(value)
        chunks += [f'<line x1="72" y1="{py:.2f}" x2="442" y2="{py:.2f}" stroke="#dbe4ed"/>',
                   f'<text x="62" y="{py + 4:.2f}" text-anchor="end">{_number(value, 1)}</text>',
                   f'<text x="{px:.2f}" y="297" text-anchor="middle">{_number(value, 1)}</text>']
    chunks.append('<line x1="72" y1="276" x2="442" y2="46" stroke="#64748b" stroke-dasharray="5 4"/>')
    for point in sampled.itertuples():
        chunks.append(f'<circle cx="{x(point.actual):.2f}" cy="{y(point.prediction):.2f}" r="3" '
                      f'fill="#117c83" opacity=".5"><title>Actual {_number(point.actual)}; '
                      f'predicted {_number(point.prediction)}</title></circle>')
    observed = 'Observed PCI rate (points/year)' if signed_rate else 'Observed deduct-family total'
    if individual:
        observed = 'Observed individual deduct total'
    predicted = 'Predicted PCI rate (points/year)' if signed_rate else 'Predicted total'
    chunks += [f'<text x="257" y="323" text-anchor="middle">{observed}</text>',
               f'<text transform="translate(17 162) rotate(-90)" text-anchor="middle">{predicted}</text>',
               '</svg>', f'<p class="caption">{len(sampled):,} of {len(frame):,} holdout points shown. '
               'Dashed line: perfect prediction. Complete predictions are exported.</p>']
    return ''.join(chunks)


def _importance_chart(frame: pd.DataFrame, *, metric: str = "mae") -> str:
    if frame.empty or not {"feature", "importance_mean", "kind"} <= set(frame):
        return '<p class="empty">No feature-importance estimates available.</p>'
    subset = frame.loc[frame.kind.eq("feature")].copy()
    subset["importance_mean"] = pd.to_numeric(subset.importance_mean, errors="coerce")
    subset = subset.loc[np.isfinite(subset.importance_mean)].sort_values(
        ["importance_mean", "feature"], ascending=[False, True]).head(10)
    if subset.empty:
        return '<p class="empty">No individual-feature estimates available.</p>'
    std = pd.to_numeric(subset.get("importance_std", pd.Series(0., index=subset.index)), errors="coerce").fillna(0)
    low = min(0., float((subset.importance_mean - std).min()))
    high = max(0., float((subset.importance_mean + std).max()))
    if high == low:
        high = 1.
    span = high - low
    x = lambda v: 210 + (float(v) - low) / span * 270
    zero = x(0)
    height = len(subset) * 42 + 62
    chunks = [f'<svg viewBox="0 0 510 {height}" role="img" aria-label="Held-out permutation feature importance">',
              f'<line x1="{zero:.2f}" y1="8" x2="{zero:.2f}" y2="{height - 52}" stroke="#8da1b2"/>']
    for i, (index, row) in enumerate(subset.iterrows()):
        top = 12 + i * 42
        value, uncertainty = float(row.importance_mean), float(std.loc[index])
        label = str(row.feature)
        short = label if len(label) <= 26 else label[:24] + '…'
        climate = _true(row.get("is_climate", False))
        colour = '#117c83' if climate else '#6979a2'
        chunks += [f'<text x="198" y="{top + 18}" text-anchor="end"><title>{_text(label)}</title>{_text(short)}</text>',
                   f'<rect x="{min(zero, x(value)):.2f}" y="{top}" width="{abs(x(value) - zero):.2f}" '
                   f'height="25" rx="3" fill="{colour}"><title>{_text(label)}: {_number(value)} '
                   f'± {_number(uncertainty)}; {"climate" if climate else "other predictor"}</title></rect>',
                   f'<line x1="{x(value - uncertainty):.2f}" y1="{top + 12}" '
                   f'x2="{x(value + uncertainty):.2f}" y2="{top + 12}" stroke="#1b3148"/>']
    chunks += [f'<text x="210" y="{height - 29}">{_number(low)}</text>',
               f'<text x="480" y="{height - 29}" text-anchor="end">{_number(high)}</text>',
               f'<text x="345" y="{height - 8}" text-anchor="middle">Increase in holdout {metric.upper()}</text></svg>',
               '<p class="caption">Top 10 predictors. Teal: climate; violet: other inputs. Lines show '
               'repeat standard deviation, not confidence intervals. Values near or below zero show '
               'little measured contribution in this model.</p>']
    return ''.join(chunks)


def _coverage(audit: dict, *, has_rate: bool = False, has_deduct: bool = True) -> str:
    original = audit.get("task_mode") == "original_pipeline"
    climate = audit.get("climate", {})
    if not isinstance(climate, dict):
        climate = {}
    observations = audit.get("observations", audit.get("accounting", {}))
    if not isinstance(observations, dict):
        observations = {}
    accounting = observations.get("accounting", observations)
    if not isinstance(accounting, dict):
        accounting = {}
    rows = []
    for key, label in [("input_rows", "Input inspections"), ("accepted_rows", "Accepted inspections"),
                       ("rejected_rows", "Rejected inspections"), ("duplicate_rows", "Duplicate records")]:
        if _finite(accounting.get(key)):
            rows.append([label, _number(accounting[key], 0)])
    for key, label in [("rows", "Climate rows"), ("eligible_rows", "Rows with complete eligible climate"),
                       ("rows_with_climate", "Rows with climate"),
                       ("missing_location_rows", "Rows missing a location"),
                       ("missing_climate_rows", "Rows missing climate"),
                       ("lookback_days", "Historical climate window (days)")]:
        if _finite(climate.get(key)):
            rows.append([label, _number(climate[key], 0)])
    climate_counts = climate.get("counts", {})
    if isinstance(climate_counts, dict):
        for key, label in [("missing_location", "Missing location"),
                           ("incomplete_hourly_coverage", "Incomplete hourly climate coverage"),
                           ("window_before_era5_coverage", "Window before ERA5 coverage"),
                           ("invalid_existing_features", "Invalid supplied climate features")]:
            if _finite(climate_counts.get(key)):
                rows.append([label, _number(climate_counts[key], 0)])
    for key, label in [("model_rows", "Inspection pairs available to modeling" if original else "Inspections available to modeling"),
                       ("excluded_climate_rows", "Inspections excluded for climate coverage")]:
        if _finite(audit.get(key)):
            rows.append([label, _number(audit[key], 0)])
    result = '<section><h2>Coverage and interpretation</h2>'
    if rows:
        result += _table(["Measure", "Count / value"], rows)
    features = audit.get("features", [])
    if not features and isinstance(audit.get("predictors"), list):
        features = [v.get("feature") for v in audit["predictors"]
                    if isinstance(v, dict) and v.get("feature") and v.get("selected", True)]
    if isinstance(features, list) and features:
        result += '<p>Predictors: ' + _text(', '.join(str(v) for v in features)) + '.</p>'
    if climate.get("mode"):
        result += '<p>Climate source mode: <strong>' + _text(climate["mode"]) + '</strong>.'
        if climate.get("historical_window_verified") is True and _finite(climate.get("lookback_days", audit.get("lookback_days"))):
            result += ' Historical window: ' + _number(climate.get("lookback_days", audit.get("lookback_days")), 0) + ' days.'
        result += '</p>'
    if climate.get("historical_window_verified") is False:
        result += ('<p class="notice">Historical timing of supplied climate features was not independently '
                   'verified. Confirm that they use no information after the inspection before interpreting '
                   'predictive performance.</p>')
    partition = audit.get("partition", {})
    if not isinstance(partition, dict):
        partition = {}
    grouping = partition.get("grouping")
    group_labels = {"climate_location": "Groups joined by shared ERA5 grid locations",
                    "declared_group": "Declared network/group identities",
                    "section_identity": "Section identities"}
    if original and isinstance(grouping, str) and grouping not in group_labels:
        group_labels[grouping] = _text(grouping)
    if grouping in group_labels:
        result += '<p>Validation grouping: <strong>' + group_labels[grouping] + '</strong>.'
        if _finite(partition.get("declared_groups")):
            result += ' Declared groups: ' + _number(partition["declared_groups"], 0) + '.'
        if _finite(partition.get("validation_groups")):
            result += ' Final validation groups: ' + _number(partition["validation_groups"], 0) + '.'
        result += '</p>'
    if original and partition.get("grid_limitation"):
        result += '<p class="notice">' + _text(partition["grid_limitation"]) + '</p>'
    if grouping == "section_identity":
        result += ('<p class="notice">Validation groups identify sections. Related sections may share a '
                   'network or climate location across partitions; this run does not establish performance '
                   'at new independent locations.</p>')
    if original:
        if has_deduct:
            result += ('<p>Deduct targets are observed totals at the <strong>end inspection of each '
                   'eligible original-pipeline pair</strong>. The original pairing, distress, PCI and '
                   'Shapley preparation stages determine this population. These targets are not annual '
                   'deduct changes. Target-specific missing values remain excluded only for that target.</p>')
        if has_rate:
            result += ('<p>The separate <strong>DetRatePerYear</strong> target is signed annual PCI change: '
                       '(PCI_end − PCI_start) × 365 / delta_days. Negative values mean deterioration; '
                       'zero means no recorded PCI change. Its errors are in PCI points/year, while '
                       'deduct-total errors are in deduct points. These targets are reported separately.</p>')
        result += ('<p class="notice">The original climate definitions are preserved: interval exposures, '
                   'pavement-grade statistics and construction-aging calculations use their original '
                   'windows. Some statistics use weather outside the inspection interval. This is '
                   '<strong>retrospective explanatory modeling</strong>, not a prospective forecast. '
                   'Importance measures predictive association, not causal impact.</p>'
                   '<p>Starting-inspection predictors admitted by the original feature audit are retained. '
                   'End-inspection outcomes and other target columns are excluded from predictors. '
                   'Different target availability and export coverage can affect comparisons.</p>')
    else:
        result += ('<p>Targets are observed deduct-family totals at each inspection, summed from exported '
                   'deduct channels. An unexported channel is not a confirmed zero. Different target populations '
                   'and export coverage can affect comparisons; inspect row and group counts alongside scores.</p>'
                   '<p>The intended climate window ends before the inspection. This is an '
                   'observational prediction study; importance measures predictive association, not causal impact. '
                   'Same-inspection PCI, other deduct outcomes, identities, and distress quantities are excluded '
                   'from the predictors.</p>')
    weight_note = ('Each observation is weighted by its inspection interval in days, preserving the original '
                   'pipeline weight role.' if audit.get("metric_weighting") == "interval_days" else
                   'Each validation group receives equal total weight.')
    result += ('<p>Groups retain the same development/holdout assignment across targets. Model selection '
               'uses development cross-validation; holdout data are reserved for evaluation. Repeated '
               'inspections are grouped. ' + weight_note + ' '
               'Comparing many targets on this holdout is exploratory; confirm the strongest results on '
               'additional independent data.</p></section>')
    return result



def _model_results(summary, leaders, comparisons, family_importance, candidate_importance, primary_importance,
                   curves, comparison_predictions, primary_scores):
    """Index explanations and scores by exact task, model and predictor set, including older runs."""
    models = {(r["candidate"], r["feature_set"]): r for r in leaders.to_dict("records")}
    for r in comparisons.to_dict("records"):
        key = (r["candidate"], r["feature_set"])
        models[key] = {**models.get(key, {}), **r}
    metric = summary["importance_metric"]
    impacts = {}
    for frame in (family_importance, candidate_importance):
        if not frame.empty:
            block = frame.loc[frame.metric.eq(metric) & frame.kind.eq("feature")]
            impacts.update({key: values for key, values in block.groupby(["candidate", "feature_set"], sort=False)})
    baseline = "mean" if _is_signed_rate(summary) else "median"
    # Older runs save the selected, nonclimate, and training-baseline predictions together.
    for feature_set, name, prefix in [("all", summary.get("candidate"), "holdout"),
                                      ("nonclimate", summary.get("nonclimate_candidate"), "nonclimate"),
                                      ("all", baseline, "baseline"), ("nonclimate", baseline, "baseline")]:
        if not name or pd.isna(name):
            continue
        key = (name, feature_set)
        if prefix == "baseline" and key not in models:
            continue
        row = models.setdefault(key, {"candidate": name, "feature_set": feature_set})
        if row.get("comparison_status", row.get("candidate_status", "completed")) != "completed":
            continue
        if prefix in primary_scores:
            row.update(primary_scores[prefix])
        else:
            fields = ("rmse", "mae", "r2", "target_mean", "target_median") if prefix == "holdout" else ("rmse", "mae", "r2")
            for statistic in fields:
                value = summary.get(prefix + "_" + statistic)
                if _finite(value):
                    row["holdout_" + statistic] = value
        if prefix == "holdout" and not primary_importance.empty:
            impacts.setdefault(key, primary_importance)
    if {"candidate", "feature_set"} <= set(comparison_predictions):
        for key, group in comparison_predictions.groupby(["candidate", "feature_set"], sort=False):
            row = models.get(key)
            if row is None or row.get("comparison_status", "completed") != "completed":
                continue
            expected = row.get("holdout_rows")
            values = prediction_values(group, expected if _finite(expected) else summary.get("holdout_rows"))
            if values is not None:
                row.update(_holdout_scores(*values))
    for key, row in models.items():
        name, feature_set = key
        skill = row.get("cv_" + metric + "_skill")
        if not _finite(skill):
            reference = models.get((baseline, feature_set), {}).get("cv_" + metric)
            value = row.get("cv_" + metric)
            if _finite(value) and _finite(reference) and float(reference) > 0:
                skill = 1 - float(value) / float(reference)
        baseline_loss = summary.get("baseline_" + metric)
        holdout_skill = row.get(metric + "_skill")
        if not _finite(holdout_skill) and _finite(row.get("holdout_" + metric)) and _finite(baseline_loss) and baseline_loss > 0:
            holdout_skill = 1 - row["holdout_" + metric] / baseline_loss
        raw_target = summary.get("original_target")
        yield {**row, "material": summary["material"],
               "target": raw_target if isinstance(raw_target, str) and raw_target else summary["target"],
               "display_target": _target_label(summary), "curve": curves.get(key), "holdout_skill": holdout_skill,
               "units": summary["target_units"], "metric": metric, "skill": skill, "is_baseline": name == baseline,
               "impact": impacts.get(key, pd.DataFrame())}


def _ranked_models(rows):
    """Rank model/target/predictor-set entries within the material supplied by the caller."""
    def eligible(row):
        return (not row["is_baseline"] and _finite(row["skill"]) and _finite(row.get("holdout_mae"))
                and _finite(row.get("holdout_rmse")) and row.get("comparison_status", "completed") == "completed")

    ranked = sorted(rows, key=lambda r: (not eligible(r), -float(r["skill"]) if _finite(r["skill"]) else np.inf,
                                          r["target"], r["candidate"], r["feature_set"]))
    top = [r for r in ranked if eligible(r)][:5]
    score_fields = [("Holdout RMSE", "holdout_rmse"), ("Holdout MAE", "holdout_mae"),
                    ("Holdout R²", "holdout_r2"), ("Target mean", "holdout_target_mean"),
                    ("Target median", "holdout_target_median")]
    score_headers = [heading for heading, _ in score_fields]
    headers = ["Target", "Model", "Predictors", "CV skill", *score_headers, "Units"]
    context = ('<p>RMSE, MAE, R² and both target summaries use the saved weights on the model’s holdout rows. '
               'Mean and median describe the observed target in the units shown. R² is unitless. A dash marks '
               'an unavailable statistic, including R² when every observed value is the same.</p>')

    def score_cells(row):
        return [_number(row.get(field)) for _, field in score_fields]

    def cells(row):
        return [row["display_target"], row["candidate"], row["feature_set"], _percent(row["skill"]),
                *score_cells(row), row["units"]]

    def impact(row):
        if row["is_baseline"]:
            return '<p>Constant baseline prediction. It uses no features.</p>'
        if row["impact"].empty:
            status = row.get("importance_status")
            return '<p class="empty">Feature impact unavailable' + (f' ({_text(status)})' if pd.notna(status) else '') + '.</p>'
        estimates = row["impact"]
        support_col = "heuristic_support" if "heuristic_support" in estimates else "reliable"
        notice = ('<p class="caption">Exploratory ranking. The model did not meet the holdout support '
                  'and improvement criteria.</p>' if support_col in estimates
                  and not estimates[support_col].map(_true).all() else '')
        return notice + _importance_chart(estimates, metric=row["metric"])

    def diagnostics(row):
        status = row.get("comparison_status") or row.get("candidate_status")
        if pd.isna(status):
            status = "Evaluated on holdout" if _finite(row.get("holdout_rmse")) else "Holdout unavailable"
        scores = _table(["Status", "CV RMSE", "CV MAE", *score_headers, "Units"], [
            [status, _number(row.get("cv_rmse")), _number(row.get("cv_mae")), *score_cells(row), row["units"]]])
        return scores + '<div class="charts"><div><h3>Feature impact</h3>' + impact(row) + '</div><div>' + lift_chart(
            row["curve"], row["units"]) + '</div></div>'

    overview = ('<p>Ranked within this pavement type by development cross-validation skill, the fractional error '
                'reduction against the same target’s constant baseline. Deduct targets use MAE and signed PCI '
                'rates use RMSE. Each entry is one model, target and predictor set.</p>')
    overview += context
    overview += (_table(headers, [cells(r) for r in top]) if top else
                 '<p class="empty">No fitted candidate has both holdout errors and a defined CV skill.</p>')
    top_details = picker("Model and target", [
        (" · ".join((r["candidate"], r["display_target"], r["feature_set"])), diagnostics(r)) for r in top
    ]) if top else '<p>No ranked models.</p>'
    others = {}
    for row in ranked[len(top):]:
        others.setdefault(row["display_target"], []).append(row)
    choices = []
    for target, group in sorted(others.items()):
        entries = [(r["candidate"] + " · " + r["feature_set"], diagnostics(r))
                   for r in sorted(group, key=lambda r: (r["candidate"], r["feature_set"]))]
        choices.append((target, picker("Model", entries)))
    other_details = context + picker("Target", choices) if choices else '<p>No additional model attempts.</p>'
    return overview, context + top_details, other_details


def _model_report_card(rows):
    """Compare each exact candidate across targets without averaging errors with different units."""
    if not rows:
        return '<p class="empty">No model attempts were recorded for this material.</p>'
    choices = []
    for feature_set in sorted({row["feature_set"] for row in rows}):
        groups = {}
        targets = set()
        for row in rows:
            if row["feature_set"] == feature_set:
                groups.setdefault(row["candidate"], []).append(row)
                targets.add(row["target"])
        entries, scored_models = [], []
        for model, attempts in groups.items():
            evaluated = [r for r in attempts if _finite(r["holdout_skill"])
                         and _finite(r.get("holdout_" + r["metric"]))
                         and r.get("comparison_status", "completed") == "completed"]
            evaluated.sort(key=lambda r: (-r["holdout_skill"], r["target"]))
            gains = [r["holdout_skill"] for r in evaluated]
            median = float(np.median(gains)) if gains else None
            def describe(r):
                return r["display_target"] + " (" + _percent(r["holdout_skill"]) + ")"
            entries.append((median, [model, str(len(evaluated)) + " / " + str(len(targets)),
                str(sum(g > 0 for g in gains)), _percent(median),
                describe(evaluated[0]) if gains else "—", describe(evaluated[-1]) if gains else "—"]))
            if gains and not all(r["is_baseline"] for r in attempts):
                scored_models.append((model, median, {r["target"]: r["holdout_skill"] for r in evaluated}))
        entries.sort(key=lambda e: (e[0] is None, -(e[0] or 0), e[1][0]))
        insight = ""
        scored_models.sort(key=lambda item: (-len(item[2]), -item[1], item[0]))
        if len(scored_models) >= 2:
            (first, _, first_scores), (second, _, second_scores) = scored_models[:2]
            common = sorted(first_scores.keys() & second_scores.keys())
            if common:
                differences = [first_scores[key] - second_scores[key] for key in common]
                wins = sum(d > 1e-12 for d in differences)
                ties = sum(abs(d) <= 1e-12 for d in differences)
                insight = (f'<p>Among learned models, {_text(first)} and {_text(second)} lead by target coverage '
                           f'and then median skill. On {len(common)} shared targets, {_text(first)} had lower '
                           f'holdout error on {wins}, tied on {ties}, and higher error on {len(common)-wins-ties}.</p>')
        table = _table(["Model", "Targets scored / available", "Targets beating baseline", "Median holdout skill",
                        "Largest skill", "Smallest skill"], [entry for _, entry in entries])
        choices.append((feature_set, insight + table))
    return ('<p>Each target gets one vote. Positive skill means lower holdout error than its training baseline. '
            'Deducts use MAE and signed PCI rate uses RMSE. Check target coverage before comparing medians. '
            'Differences across model families describe predictive performance on these airfields.</p>'
            + picker("Predictor set", choices))


def _column_labels(value, names):
    """Display source labels for a saved JSON list of permuted columns."""
    try:
        fields = json.loads(value)
    except (TypeError, ValueError):
        return str(value)
    if not isinstance(fields, list):
        return str(value)
    return ", ".join(str(names.get(field, field)) for field in fields if isinstance(field, str))


def _display_features(frame, names):
    if frame.empty or "feature" not in frame or not names:
        return frame
    return frame.assign(feature=frame.feature.map(lambda field: names.get(field, field)))


DOWNLOADS = '<nav aria-label="Download complete results">' + ' '.join(
    f'<a href="{name}.csv">{label} CSV</a>' for name, label in (
        ("target_summary", "Target summary"), ("feature_importance", "Feature importance"),
        ("model_leaderboard", "Model comparisons"), ("predictions", "Predictions"),
        ("family_summary", "Family comparisons"), ("candidate_importance", "Candidate feature impact"),
        ("family_importance", "Family explanations"), ("candidate_comparisons", "All candidate scores"),
        ("candidate_predictions", "All candidate predictions"), ("model_runtime", "Runtime"),
        ("two_stage_metrics", "Two-stage metrics"), ("two_stage_predictions", "Two-stage components"))) + '</nav>'


def _material_insights(summary_table, importance_table):
    rate_table = summary_table.loc[summary_table.target_kind.eq("signed_pci_rate")].sort_values(["material", "target"])
    deduct_table = summary_table.loc[summary_table.target_kind.ne("signed_pci_rate")]
    individual = deduct_table.target_dataset.eq("individual")
    groups = [
        (rate_table, True, 'Signed PCI rate models', 'Predictors of signed PCI rate'),
        (deduct_table.loc[~individual], False, 'Which deduct families are most predictable?', 'Predictors across deduct families'),
        (deduct_table.loc[individual], False, 'Which individual deducts are most predictable?', 'Predictors across individual deducts'),
    ]
    main = ''
    for table, signed_rate, heading, _ in groups:
        if table.empty:
            continue
        baseline_name = 'weighted mean' if signed_rate else 'median'
        main += '<section><h2>' + heading + '</h2>'
        if signed_rate:
            main += ('<p>DetRatePerYear is signed annual PCI change in <strong>PCI points/year</strong>. '
                     'Negative values mean deterioration. Models are selected by development weighted RMSE '
                     'and shown by surface, separately from deduct totals. MAE skill is a secondary diagnostic.</p>')
        else:
            main += '<p>Ranked by holdout <strong>MAE skill</strong>. Errors are in <strong>deduct points</strong>.</p>'
        main += ('<p>MAE skill is 1 − model MAE / baseline MAE. Positive values improve on the training-derived '
                 + baseline_name + ' baseline; zero means no improvement; negative means worse. '
                 'An undefined score is shown as — when baseline error is zero. '
                 'R² compares predictions with the holdout mean; negative R² indicates poor fit. '
                 'MAE and RMSE use the saved observation weights; RMSE gives larger errors more influence.</p>')
        overview_rows = [[_target_label(v), str(v.get("status") or '—'),
                          _number(v.get("holdout_mae")), _number(v.get("holdout_rmse")),
                          _percent(v.get("mae_skill")), _number(v.get("holdout_r2")),
                          _number(v.get("valid_target_rows"), 0) + ' / ' + _number(v.get("valid_target_groups"), 0),
                          _percent(v.get("nonzero_fraction")) + (' · mostly zero' if _true(v.get("mostly_zero_target")) else '')]
                         for v in table.to_dict("records")]
        main += _table(["Target", "Status", "Weighted holdout MAE", "Weighted holdout RMSE",
                        "MAE skill", "R²", "Valid rows / groups", "Nonzero"], overview_rows)
        main += ('<p class="caption">Raw errors are not used to rank targets with different scales. '
                 'A mostly zero target can have small error while remaining difficult to predict when '
                 'nonzero values occur. “Mostly zero” flags targets with fewer than 5% nonzero eligible '
                 'observations; it is descriptive, not an accuracy judgment.</p></section>')
    if summary_table.empty:
        main += '<section><p>No target tasks were recorded.</p></section>'
    for table, signed_rate, _, heading in groups:
        strongest = []
        for row in table.to_dict("records"):
            if importance_table.empty:
                break
            subset = importance_table.loc[(importance_table.material == row["material"]) &
                                         (importance_table.target == row["target"]) &
                                         (importance_table.kind == "feature")].sort_values(
                                             ["importance_mean", "feature"], ascending=[False, True])
            labels = []
            for feature in subset.head(3).to_dict("records"):
                labels.append(str(feature["feature"]) + (' [climate]' if _true(feature["is_climate"]) else '')
                              + ' (' + _percent(feature.get("baseline_relative_importance")) + ')')
            if labels:
                strongest.append([_target_label(row),
                                  'positive holdout skill' if _true(row.get("importance_reliable")) else 'exploratory',
                                  '; '.join(labels)])
        if strongest:
            metric = 'RMSE' if signed_rate else 'MAE'
            main += '<section><h2>' + heading + '</h2>'
            if signed_rate:
                main += SIGNED_PREDICTOR_GUIDE
            main += _table(["Target", "Interpretation", "Top predictors (" + metric + " increase / baseline " + metric + ")"], strongest)
            main += ('<p class="caption">Percentages describe permutation error increases relative to each '
                     'target’s baseline error. They are not percentages of explained variance and need not '
                     'sum to 100%. Correlated inputs can share or mask importance; the climate-block result '
                     'helps assess their combined contribution.</p></section>')
    return main


def build_study_report(out: Path, summaries: list[dict], audit: dict,
                       model_root: Path | None = None, *, surfaces=()) -> None:
    """Consolidate model tables and write a self-contained private HTML report."""
    out = Path(out)
    reject_links(out)
    if not out.is_dir():
        raise SafeError("REPORT_RUN_DIRECTORY_REQUIRED")
    model_root = Path(model_root) if model_root is not None else out
    reject_links(model_root)
    if not model_root.is_dir():
        raise SafeError("REPORT_MODEL_DIRECTORY_REQUIRED")
    original = audit.get("task_mode") == "original_pipeline"
    summaries = list(summaries)
    catalog = target_catalog(model_root, summaries, full=original)
    labels = {material: target_labels(entries) for material, entries in catalog.items()}
    seen, records, importance_tables, prediction_tables, leader_tables = set(), [], [], [], []
    cards = {}
    model_rows = []
    stage_prediction_tables, stage_metric_tables = [], []
    comparison_specs = {"candidate_comparisons.csv": COMPARISON_COLUMNS, "family_summary.csv": FAMILY_COLUMNS,
        "candidate_predictions.csv": CANDIDATE_PREDICTION_COLUMNS, "family_importance.csv": FAMILY_IMPORTANCE_COLUMNS,
        "candidate_importance.csv": FAMILY_IMPORTANCE_COLUMNS, "model_runtime.csv": TIMING_COLUMNS}
    comparison_tables = {name: [] for name in comparison_specs}
    for summary in summaries:
        material, target = str(summary.get("material", "")), str(summary.get("target", ""))
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", material)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", target)):
            raise SafeError("INVALID_REPORT_TASK")
        if (material, target) in seen:
            raise SafeError("DUPLICATE_REPORT_TASK")
        seen.add((material, target))
        row = {key: summary.get(key) for key in SUMMARY_COLUMNS}
        row["target_dataset"] = summary.get("target_dataset", "family")
        names = labels[material]
        row["display_target"] = names.get(target, _target_label(row))
        signed_rate = _is_signed_rate(row)
        row["target_kind"] = "signed_pci_rate" if signed_rate else "deduct_total"
        row["target_units"] = "PCI points/year" if signed_rate else "deduct points"
        row["baseline_kind"] = "weighted_mean" if signed_rate else "weighted_median"
        row["importance_metric"] = "rmse" if signed_rate else "mae"
        prevalence = row.get("nonzero_fraction")
        row["mostly_zero_target"] = (float(prevalence) < SPARSE_NONZERO_THRESHOLD
                                     if _finite(prevalence) else None)
        root = _path(model_root, "materials", material, target)
        predictions = _read(_path(root, "holdout_predictions.csv"))
        importance = _read(_path(root, "importance.csv"))
        leaders = _read(_path(root, "leaderboard.csv"))
        stage_predictions = _read(_path(root, "two_stage_predictions.csv"))
        stage_metrics = _read(_path(root, "two_stage_metrics.csv"))
        task_comparisons = {name: _read(_path(root, name)) for name in comparison_specs}
        for name, frame in task_comparisons.items():
            if not frame.empty:
                frame.insert(0, "target", target)
                frame.insert(0, "material", material)
                comparison_tables[name].append(frame)
        primary_scores = _metrics(row, predictions)
        records.append(row)
        for frame, collection in [(predictions, prediction_tables), (importance, importance_tables), (leaders, leader_tables),
                                  (stage_predictions, stage_prediction_tables), (stage_metrics, stage_metric_tables)]:
            if not frame.empty:
                frame.insert(0, "target", target)
                frame.insert(0, "material", material)
                collection.append(frame)
        if not importance.empty:
            importance["metric"] = row["importance_metric"]
            denominator = row.get("baseline_rmse" if signed_rate else "baseline_mae")
            importance["baseline_relative_importance"] = (
                pd.to_numeric(importance.importance_mean, errors="coerce") / float(denominator)
                if _finite(denominator) and float(denominator) > 0 else np.nan)
        model_rows.extend(_model_results(row, leaders, task_comparisons["candidate_comparisons.csv"],
                                         task_comparisons["family_importance.csv"], task_comparisons["candidate_importance.csv"],
                                         importance, prediction_curves(_path(root, "oof_predictions.csv"),
                                             task_comparisons["candidate_predictions.csv"], predictions, row),
                                         task_comparisons["candidate_predictions.csv"], primary_scores))
        importance = _display_features(importance, names)
        reliable = _true(row.get("importance_reliable"))
        label = _target_label(row)
        detail = '<section class="target"><h2>' + _text(material + ' · ' + label) + '</h2>'
        detail += '<p><span class="badge">' + _text(row.get("status") or 'unknown') + '</span> Model: <strong>'
        detail += _text(row.get("candidate") or '—') + '</strong>.</p>'
        if signed_rate:
            detail += ('<p>Signed annual PCI change: negative values mean deterioration and zero means '
                       'no recorded PCI change. Model selection uses development weighted RMSE. '
                       'MAE skill compares with the training-derived weighted mean and remains a separate diagnostic.</p>')
        detail += '<p>Weighted holdout MAE and RMSE are in ' + _text(row["target_units"]) + '.</p>'
        failed, unavailable = row.get("candidate_failure_count"), row.get("candidate_unavailable_count")
        if (_finite(failed) and failed > 0) or (_finite(unavailable) and unavailable > 0):
            detail += ('<p class="notice">Candidate attempts with errors: ' + _number(failed, 0) +
                       '; unavailable or unsupported: ' + _number(unavailable, 0) +
                       '. See the model comparisons CSV for each status.</p>')
        if _finite(row.get("comparison_failure_count")) and row["comparison_failure_count"] > 0:
            detail += '<p class="notice">Comparison attempts with errors: ' + _number(row["comparison_failure_count"], 0) + '. See all candidate scores for statuses.</p>'
        if row.get("importance_status") in {"failed", "timed_out"}:
            detail += '<p class="notice">Primary feature explanation status: ' + _text(row["importance_status"]) + '.</p>'
        detail += _table(["MAE skill", "Holdout R²", "Weighted holdout MAE", "Weighted holdout RMSE",
                          "Weighted target mean", "Weighted target median", "Baseline MAE", "Baseline RMSE",
                          "Holdout rows / groups"], [[
            _percent(row.get("mae_skill")), _number(row.get("holdout_r2")),
            _number(row.get("holdout_mae")), _number(row.get("holdout_rmse")), _number(row.get("holdout_target_mean")),
            _number(row.get("holdout_target_median")), _number(row.get("baseline_mae")), _number(row.get("baseline_rmse")),
            _number(row.get("holdout_rows"), 0) + ' / ' + _number(row.get("holdout_groups"), 0)]])
        if row["mostly_zero_target"]:
            detail += ('<p class="notice">Mostly zero target: ' + _percent(prevalence) +
                       ' of eligible observations are nonzero (flag threshold: below 5%). '
                       'Small overall error can hide poor predictions of the uncommon nonzero values.</p>')
        if row.get("status") == "constant_target":
            if row.get("constant_target_scope") == "development":
                detail += ('<p>The target is constant in the development data. The median baseline is '
                           'evaluated on holdout observations, which may have different values; learned '
                           'feature importance is unavailable.</p>')
            else:
                detail += '<p>The modeling stage flagged a constant target; learned feature importance is unavailable.</p>'
        if not reliable:
            detail += ('<p class="notice">Feature rankings are exploratory: this target has not demonstrated '
                       'reliable improvement over the baseline. Do not interpret low importance as evidence '
                       'that a feature has no relationship with the target.</p>')
        climate_skill = "climate_added_rmse_skill" if signed_rate else "climate_added_skill"
        climate_metric = "RMSE" if signed_rate else "MAE"
        if _finite(row.get(climate_skill)):
            detail += ('<p>Adding climate changed holdout ' + climate_metric + ' by <strong>' +
                       _percent(row[climate_skill]) + '</strong> relative to the model selected '
                       'using other predictors alone. Positive means lower error; this comparison includes '
                       'model selection and is not a causal effect.</p>')
        if not signed_rate and not stage_metrics.empty:
            component_holdout = stage_metrics.loc[stage_metrics.partition.eq("holdout") & stage_metrics.feature_set.eq("all")]
            if not component_holdout.empty:
                component = component_holdout.iloc[0]
                detail += '<h3>Two-stage conditional-mean diagnostics</h3>'
                detail += ('<p>Occurrence probability times positive mean estimates the overall mean. '
                           'It need not minimize MAE on zero-heavy data. The diagnostic model is selected '
                           'within its family using development CV MAE; the primary selection is unchanged.</p>')
                detail += _table(["Diagnostic model", "Mean RMSE", "Occurrence Brier", "Log loss", "Positive severity RMSE"], [[
                    str(component.candidate), _number(component.mean_prediction_rmse),
                    _number(component.occurrence_brier), _number(component.occurrence_log_loss),
                    _number(component.positive_severity_rmse)]])
        families = task_comparisons["family_summary.csv"]
        if not families.empty:
            detail += '<details><summary>Model-family comparisons and explanations</summary>'
            choice_metric = 'weighted RMSE' if signed_rate else 'MAE'
            choice_column = 'cv_rmse' if signed_rate else 'cv_mae'
            detail += ('<p>Representatives are selected independently per family and feature set using development CV '
                       + choice_metric + '. '
                       'Holdout scores evaluate those choices. Importance is exploratory predictive reliance; '
                       'repeat SD is permutation variability, not a confidence interval. Climate comparisons are not causal.</p>')
            all_families = families.loc[families.feature_set.eq("all")]
            detail += _table(["Family", "CV choice", "Status", "CV " + choice_metric,
                              "Weighted holdout RMSE", "Holdout MAE skill", "Climate added " + climate_metric + " skill", "Explanation status"], [
                [str(r.get("family", "")), str(r.get("candidate", "")), str(r.get("comparison_status", "")),
                 _number(r.get(choice_column)), _number(r.get("holdout_rmse")),
                 _percent(r.get("mae_skill")), _percent(r.get(climate_skill)), str(r.get("importance_status", ""))]
                for r in all_families.to_dict("records")])
            family_importance = task_comparisons["family_importance.csv"]
            if not family_importance.empty:
                for family, values in family_importance.loc[family_importance.feature_set.eq("all")].groupby("family", sort=True):
                    for metric, block in values.groupby("metric", sort=True):
                        strongest = block.sort_values("importance_mean", ascending=False).head(8)
                        detail += '<h3>' + _text(str(family)+' · '+str(metric)) + '</h3>'
                        support_column = "heuristic_support" if "heuristic_support" in block else "reliable"
                        if not block[support_column].map(_true).all():
                            detail += '<p class="notice">Exploratory rankings: this score does not meet the support/improvement rule.</p>'
                        detail += _table(["Predictor / block", "Columns", "Error increase", "Repeat SD"], [
                            [names.get(r["feature"], r["feature"]), _column_labels(r["columns"], names), _number(r["importance_mean"]), _number(r["importance_std"])]
                            for r in strongest.to_dict("records")])
            detail += '</details>'
        if not importance.empty and "kind" in importance:
            blocks = importance.loc[importance.kind.eq("climate_block")]
            if len(blocks):
                block = blocks.iloc[0]
                detail += ('<p>Permuting the whole climate block increased ' + row["importance_metric"].upper() + ' by <strong>' +
                           _number(block.get("importance_mean")) + '</strong> (repeat SD ' +
                           _number(block.get("importance_std")) + ').</p>')
        detail += '<div class="charts"><div><h3>Observed versus predicted</h3>' + _scatter(
            predictions, signed_rate=signed_rate, individual=row.get('target_dataset') == 'individual') + '</div>'
        detail += '<div><h3>Strongest predictors</h3>' + _importance_chart(importance, metric=row["importance_metric"]) + '</div></div>'
        if not importance.empty:
            feature_rows = [[str(v.get("feature", "")), 'climate' if _true(v.get("is_climate")) else 'other',
                             _number(v.get("importance_mean")), _number(v.get("importance_std"))]
                            for v in importance.to_dict("records")]
            detail += '<details><summary>All importance estimates</summary>'
            detail += _table(["Feature / block", "Type", row["importance_metric"].upper() + " increase", "Repeat SD"], feature_rows) + '</details>'
        detail += '</section>'
        cards.setdefault(material, []).append((label, detail))
    summary_table = pd.DataFrame(records, columns=SUMMARY_COLUMNS)
    # Keep different target kinds separate. Missing skill values sort last;
    # raw errors are deliberately not used to rank targets with different scales.
    if not summary_table.empty:
        summary_table = summary_table.sort_values(["target_kind", "mae_skill", "holdout_r2", "material", "target"],
                                                  ascending=[True, False, False, True, True], na_position="last")
    importance_table = pd.concat(importance_tables, ignore_index=True).reindex(columns=IMPORTANCE_COLUMNS) if importance_tables else pd.DataFrame(columns=IMPORTANCE_COLUMNS)
    prediction_table = pd.concat(prediction_tables, ignore_index=True).reindex(columns=PREDICTION_COLUMNS) if prediction_tables else pd.DataFrame(columns=PREDICTION_COLUMNS)
    leader_table = pd.concat(leader_tables, ignore_index=True).reindex(columns=LEADER_COLUMNS) if leader_tables else pd.DataFrame(columns=LEADER_COLUMNS)
    stage_prediction_columns = ["material", "target", *STAGE_PREDICTION_COLUMNS]
    stage_metric_columns = ["material", "target", *STAGE_METRIC_COLUMNS]
    stage_prediction_table = pd.concat(stage_prediction_tables, ignore_index=True).reindex(columns=stage_prediction_columns) if stage_prediction_tables else pd.DataFrame(columns=stage_prediction_columns)
    stage_metric_table = pd.concat(stage_metric_tables, ignore_index=True).reindex(columns=stage_metric_columns) if stage_metric_tables else pd.DataFrame(columns=stage_metric_columns)
    for filename, frame in [("target_summary.csv", summary_table), ("feature_importance.csv", importance_table),
                            ("predictions.csv", prediction_table), ("model_leaderboard.csv", leader_table),
                            ("two_stage_predictions.csv", stage_prediction_table), ("two_stage_metrics.csv", stage_metric_table)]:
        frame.to_csv(_path(out, filename), index=False)
    for name, columns in comparison_specs.items():
        tables = comparison_tables[name]
        combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        if name == "family_importance.csv" and "heuristic_support" not in combined and "reliable" in combined:
            combined = combined.rename(columns={"reliable": "heuristic_support"})
        combined.reindex(columns=["material", "target", *columns]).to_csv(_path(out, name), index=False)
    panel_titles = [
        ("associations", "Feature associations"), ("distributions", "Feature and target distributions"),
        ("locations", "Data points by location"), ("targets", "Target dictionary"),
        ("top-models", "Top five models"), ("top-impact", "Feature impact and lift for the top five"),
        ("other-models", "All other models"), ("report-card", "Model report card"),
        ("scores", "How to read the scores"), ("insights", "Additional insights and visualizations"),
        ("climate", "Climate calculations"), ("run", "Run details and exports"),
        ("errors-warnings", "Errors and warnings"),
    ]
    panels = {key: (heading, {}) for key, heading in panel_titles}
    findings = {}
    feature_sets = {}
    # A full run yields one surface at a time so the large modeling matrices can be released.
    for surface in surfaces:
        material, _, features, _, _ = surface
        feature_sets[material] = features
        plots = exploration_sections([surface], findings_by_surface=findings,
                                    numeric_features=audit.get("climate_features") or (),
                                    labels=labels.get(material, {}))
        for key, plot in zip(("associations", "distributions", "locations"), plots):
            panels[key][1][material] = plot
    diagnostics = diagnostics_panels(audit, records, model_rows, findings)
    materials = sorted(set(catalog) | set(feature_sets) | (diagnostics.keys() - {""}))
    all_climate = set(audit.get("climate_features") or ())
    for material in materials:
        names = labels.get(material, {})
        summaries_here = summary_table.loc[summary_table.material.eq(material)].copy()
        summaries_here["display_target"] = summaries_here.target.map(names).fillna(summaries_here.original_target)
        importance_here = _display_features(importance_table.loc[importance_table.material.eq(material)], names)
        models_here = [m for m in model_rows if m["material"] == material]
        for model in models_here:
            model["impact"] = _display_features(model["impact"], names)
        for key in ("associations", "distributions", "locations"):
            panels[key][1].setdefault(material, '<p class="empty">Eligible rows for this material are unavailable.</p>')
        for key, block in zip(("top-models", "top-impact", "other-models"), _ranked_models(models_here)):
            panels[key][1][material] = block
        features = feature_sets.get(material)
        climate = sorted(all_climate.intersection(features or ()))
        if original and material in catalog:
            manifest = _path(model_root, "materials", material, "features.json")
            if manifest.is_file():
                admitted = json.loads(manifest.read_text(encoding="utf-8"))
                features = admitted.get("features", features)
                climate = admitted.get("climate_features", climate)
        elif not original and features is None:
            features = audit.get("features")
            climate = sorted(all_climate.intersection(features or ()))
        panels["targets"][1][material] = target_dictionary_html(catalog.get(material, {}))
        panels["report-card"][1][material] = _model_report_card(models_here)
        panels["scores"][1][material] = score_guide(summaries_here, prediction_table)
        panels["insights"][1][material] = (
            _material_insights(summaries_here, importance_here) +
            '<h3>Predictor selection</h3>' + feature_guide(audit, features, climate) +
            '<h3>Target details</h3>' + picker("Target", cards.get(material, ())))
        panels["climate"][1][material] = climate_guide(climate, original=original,
            existing=audit.get("climate", {}).get("mode") == "existing")
        panels["errors-warnings"][1][material] = diagnostics.get(material, '')
    has_rate = summary_table.target_kind.eq("signed_pci_rate").any()
    has_deduct = summary_table.target_kind.ne("signed_pci_rate").any()
    # Run-wide totals have no saved material breakdown.
    coverage = _coverage({**audit, "features": [], "predictors": []}, has_rate=has_rate, has_deduct=has_deduct)
    shared = {"run": '<h3>All materials combined</h3>' + coverage + '<!-- run report links -->' + DOWNLOADS,
              "errors-warnings": '<details><summary>Run-wide checks</summary>' + diagnostics[""] + '</details>'}
    if not materials:
        shared["associations"] = '<p>No target tasks were recorded.</p>'
    title = 'Pavement target predictability study' if has_rate else 'Deduct predictability study'
    html = render_dashboard(title, 'Inspection data and model performance by pavement material',
                            panels, materials, shared=shared)
    _path(out, "dashboard.html").write_text(html, encoding="utf-8")
