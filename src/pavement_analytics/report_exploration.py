"""Descriptive charts for the rows admitted to the private modeling run."""
from __future__ import annotations

from collections import Counter
from html import escape
from math import sqrt

import numpy as np
import pandas as pd

from .study_modeling import FeatureCleaner
from .world_land import BOUNDARY_PATH, LAND_PATH


def _matrix(values, counts, rows, columns):
    if not rows or not columns:
        return '<p class="empty">No comparable fields available.</p>'
    header = ''.join(f'<th scope="col">{escape(str(col))}</th>' for col in columns)
    body = []
    for name in rows:
        cells = []
        for col in columns:
            value = values.at[name, col]
            count = int(counts.at[name, col])
            if np.isfinite(value):
                hue = 175 if value >= 0 else 25
                light = 97 - 58 * abs(value)
                ink = '#fff' if light < 48 else '#172f43'
                cell = (f'<td style="background:hsl({hue},48%,{light:.0f}%);color:{ink}" '
                        f'title="{count:,} complete pairs">{value:.2f}</td>')
            else:
                cell = f'<td title="{count:,} complete pairs">—</td>'
            cells.append(cell)
        body.append(f'<tr><th scope="row">{escape(str(name))}</th>{"".join(cells)}</tr>')
    return (f'<div class="table-wrap matrix" tabindex="0"><table><thead><tr><th>Feature</th>{header}'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def _associations(clean, features, targets):
    numeric = clean.select_dtypes(include=np.number)
    rho = numeric.corr(method="spearman", min_periods=3)
    present = clean.notna().to_numpy(dtype=np.int64)
    counts = pd.DataFrame(present.T @ present, index=clean.columns, columns=clean.columns)
    values = rho.reindex(index=features, columns=targets)
    # Correlation ratio gives nominal predictors a meaningful, unsigned association.
    for name in set(features) - set(numeric):
        for target in targets:
            pair = clean[[name, target]].dropna()
            if len(pair) < 3 or pair[name].nunique() < 2:
                continue
            y = pair[target]
            total = ((y - y.mean()) ** 2).sum()
            if total > 0:
                means = y.groupby(pair[name]).transform("mean")
                values.at[name, target] = min(1., sqrt(((means - y.mean()) ** 2).sum() / total))
    ordered = values.abs().max(axis=1).sort_values(ascending=False, kind="stable").index.tolist()
    html = _matrix(values, counts, ordered, targets)
    numeric_features = [name for name in features if name in numeric]
    if len(numeric_features) > 1:
        html += ('<details><summary>Numeric feature-to-feature associations</summary>'
                 + _matrix(rho, counts, numeric_features, numeric_features) + '</details>')
    return html


def _distribution(name, series, role):
    available = series.dropna()
    count = len(available)
    parts = [f'<figure><figcaption><small>{role}</small><strong>{escape(str(name))}</strong></figcaption>']
    if not count:
        parts.append('<p class="empty">No observed values.</p>')
    elif pd.api.types.is_numeric_dtype(series):
        low, high = float(available.min()), float(available.max())
        if low == high:
            heights, edges = [count], [low, high]
        else:
            fractions = np.linspace(0., 1., min(18, int(np.ceil(sqrt(count)))) + 1)
            # Nearly constant columns can span fewer floating-point values than requested bins.
            edges = np.unique(np.clip((1 - fractions)*low + fractions*high, low, high))
            heights, _ = np.histogram(available.to_numpy(dtype=float), bins=edges)
        width = 240 / len(heights)
        parts.append(f'<svg viewBox="0 0 264 108" role="img" aria-label="Histogram of {escape(str(name))}">')
        for i, height in enumerate(heights):
            pixels = 68 * height / max(heights)
            parts.append(f'<rect x="{12+i*width:.2f}" y="{78-pixels:.2f}" width="{width*.94:.2f}" '
                         f'height="{pixels:.2f}" fill="#16827d"><title>{edges[i]:.5g} to '
                         f'{edges[i+1]:.5g}: {height:,} rows</title></rect>')
        parts.append(f'<path d="M12 79H252" stroke="#738693"/><text x="12" y="99">{edges[0]:.4g}</text>'
                     f'<text x="252" y="99" text-anchor="end">{edges[-1]:.4g}</text>'
                     f'<text x="252" y="11" text-anchor="end">Peak {max(heights):,}</text></svg>')
    else:
        counts = available.value_counts()
        entries = list(counts.head(8).items())
        if len(counts) > 8:
            entries.append((f'Remaining {len(counts)-8} categories', counts.iloc[8:].sum()))
        maximum = max(v for _, v in entries)
        for label, size in entries:
            parts.append(f'<div class="freq">{escape(str(label))} <b>{size:,}</b>'
                         f'<span style="width:{100 * size / maximum:.2f}%"></span></div>')
    parts.append(f'<small>{count:,} observed · {len(series)-count:,} missing</small></figure>')
    return ''.join(parts)


def _location_map(locations, total):
    mapped = sum(locations.values())
    missing = total - mapped
    missing_label = "row lacks" if missing == 1 else "rows lack"
    caption = (f'<p>{mapped:,} of {total:,} modeling rows mapped to {len(locations):,} distinct locations. '
               f'{missing:,} {missing_label} valid coordinates. Each row counts once across targets.</p>')
    if not mapped:
        return caption + '<p class="empty">No valid coordinates available for a map.</p>'
    points = [(4*(lon+180), 4*(90-lat), count, lat, lon) for (lat, lon), count in locations.items()]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    width = min(1440, max(175, 1.24*(max(xs)-min(xs)), 2.48*(max(ys)-min(ys))))
    height = width/2
    left = np.clip((max(xs)+min(xs)-width)/2, 0, 1440-width)
    top = np.clip((max(ys)+min(ys)-height)/2, 0, 720-height)
    parts = [caption, f'<svg class="location-map" viewBox="{left:.3f} {top:.3f} {width:.3f} {height:.3f}" '
             'role="img" aria-label="Map of modeling row counts by location">',
             f'<rect width="1440" height="720" fill="#e4f3f5"/><path fill="#c4d3c9" stroke="#91a79a" '
             f'stroke-width="{width/2200:.3f}" fill-rule="evenodd" d="{LAND_PATH}"/>',
             f'<path fill="none" stroke="#8a9e98" stroke-width="{width/1600:.3f}" d="{BOUNDARY_PATH}"/>']
    table = []
    largest = max(locations.values())
    for x, y, size, lat, lon in sorted(points, key=lambda v: (-v[2], v[3], v[4])):
        radius = width*.016*sqrt(size/largest)
        parts.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="{radius:.4f}" fill="#067d80" '
                     f'fill-opacity=".67" stroke="#174e50" stroke-width="{min(radius/4, width/1800):.4f}">'
                     f'<title>{lat:g}°, {lon:g}° · {size:,} rows</title></circle>')
        if len(points) <= 24 and radius >= width*.009:
            parts.append(f'<text x="{x:.4f}" y="{y:.4f}" text-anchor="middle" dominant-baseline="central" '
                         f'style="font-size:{radius*.86:.3f}px;fill:white;pointer-events:none">{size:,}</text>')
        table.append(f'<tr><td>{lat:g}°</td><td>{lon:g}°</td><td>{size:,}</td></tr>')
    parts.extend(['</svg><small>Circle area represents row count. Geography from Natural Earth.</small>',
                  '<details><summary>Counts by coordinate</summary><div class="table-wrap"><table><thead>'
                  '<tr><th>Latitude</th><th>Longitude</th><th>Rows</th></tr></thead><tbody>',
                  ''.join(table), '</tbody></table></div></details>'])
    return ''.join(parts)


def _blank_values(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.isna()
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


def _surface_findings(surface, frame, clean, features, targets, coordinates, valid, numeric_features):
    issues = []

    def warn(scope, finding, count, detail):
        if count:
            issues.append(("Warning", scope, finding, int(count), "rows", detail))

    missing_coords = coordinates.apply(_blank_values).any(axis=1)
    warn(surface, "Missing coordinates", missing_coords.sum(), "At least one coordinate is blank. The map omits these rows.")
    warn(surface, "Invalid coordinates", (~missing_coords & ~valid).sum(),
         "A coordinate is nonnumeric, nonfinite or outside the latitude or longitude bounds. The map omits these rows.")
    for name in [*features, *targets]:
        is_target = name in targets
        role = "target" if is_target else "feature"
        scope = f"{surface} · {name}"
        raw = frame[name]
        blank = _blank_values(raw)
        warn(scope, f"Missing {role} values", blank.sum(),
             "Blank cells among the eligible rows before target-specific filtering.")
        values = clean[name]
        is_pci = name.casefold() in {"pci", "pci_start", "pci_end"}
        if is_target or is_pci or name in numeric_features or pd.api.types.is_numeric_dtype(values):
            numeric = pd.to_numeric(raw, errors="coerce")
            finite = np.isfinite(numeric).fillna(False)
            warn(scope, "Invalid numeric values", (~blank & ~finite).sum(),
                 "Populated cells could not be read as finite numbers.")
            values = numeric[finite]
            if is_pci:
                warn(scope, "PCI outside 0–100", (~values.between(0, 100)).sum(),
                     "Review the pavement condition index in the source inspections.")
            elif is_target and name != "DetRatePerYear":
                warn(scope, "Negative deduct total", values.lt(0).sum(),
                     "Deduct totals must be nonnegative. Signed PCI change is checked separately.")
        present = values.dropna()
        if len(present) > 1 and present.nunique() == 1:
            warn(scope, f"Constant {role}", len(present),
                 "All observed values on this surface are identical.")
    return issues


def exploration_sections(surfaces, *, findings_by_surface=None, numeric_features=()):
    """Each surface supplies its eligible table, feature names, target names and aligned coordinate rows."""
    matrices, distributions, locations, total = [], [], Counter(), 0
    for surface, frame, features, targets, coords in surfaces:
        total += len(frame)
        raw_coords = coords.reindex(index=frame.index, columns=["latitude", "longitude"])
        coords = raw_coords.apply(pd.to_numeric, errors="coerce")
        valid = coords.latitude.between(-90, 90) & coords.longitude.between(-180, 180)
        coords = coords.loc[valid].copy()
        coords.loc[coords.longitude.eq(180), "longitude"] = -180
        locations.update(coords.value_counts().to_dict())
        fields = [*features, *targets]
        clean = FeatureCleaner().fit_transform(frame[fields])
        for target in targets:
            clean[target] = pd.to_numeric(clean[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if findings_by_surface is not None and len(frame):
            findings_by_surface[surface] = _surface_findings(
                surface, frame, clean, features, targets, raw_coords, valid, numeric_features)
        heading = f'{escape(str(surface))} · {len(frame):,} rows'
        # Only the first surface opens by default to keep navigation short on large runs.
        opened = ' open' if not matrices else ''
        matrices.append(f'<details{opened}><summary>{heading}</summary>' +
                        _associations(clean, features, targets) + '</details>')
        groups = []
        for role, names in [('Target', targets), ('Feature', features)]:
            groups.append(f'<h3>{role} distributions</h3><div class="distributions">' + ''.join(
                _distribution(name, clean[name], role) for name in names) + '</div>')
        distributions.append(f'<details{opened}><summary>{heading}</summary>{"".join(groups)}</details>')
    empty = '<p class="empty">Modeling input rows are unavailable in this saved run.</p>'
    return (('<p>Feature-to-target associations on all eligible rows, before model weighting. Numeric cells show '
             'Spearman rank correlation (orange negative, teal positive). Categorical predictors use the unsigned '
             'correlation ratio. Hover for paired row counts. A dash indicates insufficient variation or support.</p>'
             + ''.join(matrices)) if matrices else empty,
            ''.join(distributions) or empty, _location_map(locations, total) if matrices else empty)
