"""Compact regression lift charts from a single model's saved validation predictions."""
from html import escape

import numpy as np
import pandas as pd


def prediction_values(frame, expected_rows=None):
    """Return predictions, actuals and weights only for a complete evaluation partition."""
    if not {"actual", "prediction", "weight"} <= set(frame) or frame.empty:
        return None
    if expected_rows is not None and pd.notna(expected_rows) and len(frame) != expected_rows:
        return None
    if "row_id" in frame and (frame.row_id.isna().any() or frame.row_id.duplicated().any()):
        return None
    data = frame[["prediction", "actual", "weight"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(data).all() or (data[:, 2] <= 0).any():
        return None
    return data.T


def _curve(frame, expected_rows=None):
    """Bin by prediction rank before computing weighted observed and predicted means."""
    values = prediction_values(frame, expected_rows)
    if values is None:
        return None
    prediction, actual, weights = values
    distinct, group, counts = np.unique(prediction, return_inverse=True, return_counts=True)
    # Midranks keep every group of tied predictions together, including a constant baseline.
    midranks = counts.cumsum() - counts / 2
    bins = np.floor(midranks * min(20, len(distinct)) / len(actual)).astype(int)[group]
    size = np.bincount(bins)
    weight = np.bincount(bins, weights=weights)
    used = size > 0
    means = [np.bincount(bins, weights=v * weights)[used] / weight[used] for v in (prediction, actual)]
    return list(zip(size[used], *means))


def prediction_curves(oof_path, comparisons, holdout, summary):
    """Prefer complete OOF data for the exact candidate and feature set; fall back to holdout."""
    curves = {}

    def add(frame, partition, expected):
        if frame.empty or not {"candidate", "feature_set"} <= set(frame):
            return
        for key, group in frame.groupby(["candidate", "feature_set"], sort=False, observed=True):
            if key not in curves:
                values = _curve(group, expected)
                if values is not None:
                    curves[key] = (partition, values)

    if oof_path.is_file():
        try:
            # Identity is used only to check uniqueness. Never put raw rows in the HTML.
            cols = {"actual", "prediction", "weight", "candidate", "feature_set", "row_id"}
            oof = pd.read_csv(oof_path, usecols=lambda col: col in cols,
                              dtype={"candidate": "category", "feature_set": "category"})
            add(oof, "Out-of-fold", summary.get("development_rows"))
        except pd.errors.EmptyDataError:
            pass
    add(comparisons, "Holdout", summary.get("holdout_rows"))
    for feature_set, field, pred_col in (("all", "candidate", "prediction"),
                                        ("nonclimate", "nonclimate_candidate", "nonclimate_prediction")):
        key = (summary.get(field), feature_set)
        if key[0] and key not in curves and pred_col in holdout:
            frame = holdout.assign(prediction=holdout[pred_col])
            values = _curve(frame, summary.get("holdout_rows"))
            if values is not None:
                curves[key] = ("Holdout", values)
    return curves


def lift_chart(curve, units, *, weighted=True):
    if not curve:
        return '<p class="empty">No complete set of saved validation predictions for this model.</p>'
    partition, bins = curve
    mean_label = "weighted mean" if weighted else "unweighted sample mean"
    partition = escape(str(partition))
    counts, predicted, observed = zip(*bins)
    lo, hi = min(*predicted, *observed), max(*predicted, *observed)
    pad = (hi - lo) * .08 if hi != lo else max(abs(lo) * .08, .1)
    lo, hi = lo - pad, hi + pad
    units = escape(str(units))
    n = len(bins)
    left, right, top, bottom = 82, 555, 34, 214
    def x(i):
        return left + (right-left) * (i / (n-1) if n > 1 else .5)
    def y(value):
        return bottom - (bottom-top) * (value-lo)/(hi-lo)
    parts = [f'<figure class="lift-chart"><strong>{partition} lift chart · {n} prediction '
             + ('bin' if n == 1 else 'bins') + '</strong>',
             '<svg viewBox="0 0 590 265" role="img" aria-label="Observed and predicted '
             'means by ascending prediction bin">']
    for tick in np.linspace(lo, hi, 5):
        parts.append(f'<path d="M{left},{y(tick):.2f}H{right}" stroke="#dce5e9"/>'
                     f'<text x="{left-7}" y="{y(tick)+4:.2f}" text-anchor="end">{tick:.3g}</text>')
    for i in sorted({0, (n-1)//2, n-1}):
        parts.append(f'<text x="{x(i):.2f}" y="{bottom+18}" text-anchor="middle">{i+1}</text>')
    parts.append('<text x="315" y="256" text-anchor="middle">Bin by predicted value (low to high)</text>')
    for colour, values, dashed in (("#176683", predicted, False), ("#bf5e20", observed, True)):
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values))
        style = ' stroke-dasharray="4 3"' if dashed else ''
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2.2"{style}/>')
        for i, v in enumerate(values):
            # Ring markers leave both symbols visible where the series coincide.
            fill, radius = ("white", 2.25) if dashed else (colour, 3.6)
            parts.append(f'<circle cx="{x(i):.2f}" cy="{y(v):.2f}" r="{radius}" fill="{fill}" stroke="{colour}">'
                         f'<title>Bin {i+1} · {counts[i]:,} rows · predicted {predicted[i]:.3g}, '
                         f'observed {observed[i]:.3g} {units}</title></circle>')
    parts.append(f'</svg><figcaption><b style="color:#176683">━ Predicted</b> · '
                 f'<b style="color:#a14b15">┄ Observed</b> · {mean_label} ({units})</figcaption>'
                 f'<small>{sum(counts):,} {partition.lower()} rows grouped into up to 20 bins by predicted value. '
                 'Tied predictions stay together. Gaps show average over- or underprediction in a bin. '
                 'Close lines can still hide large individual errors.</small>')
    if n == 1:
        parts.append('<small>A single bin provides no information about ranking.</small>')
    return ''.join(parts) + '</figure>'
