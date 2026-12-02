"""Descriptive charts for the rows admitted to the private modeling run."""
from __future__ import annotations

from html import escape
from math import ceil, sqrt

import numpy as np
import pandas as pd

from .report_navigation import picker
from .study_modeling import FeatureCleaner
from .world_land import BOUNDARY_PATH, LAND_PATH


def _matrix(values, counts, rows, columns, labels):
    if not rows or not columns:
        return '<p class="empty">No comparable fields available.</p>'
    header = ''.join(f'<th scope="col">{escape(str(labels.get(col, col)))}</th>' for col in columns)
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
        body.append(f'<tr><th scope="row">{escape(str(labels.get(name, name)))}</th>{"".join(cells)}</tr>')
    return (f'<div class="table-wrap matrix" tabindex="0"><table><thead><tr><th>Feature</th>{header}'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def _associations(clean, features, targets, labels):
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
    html = _matrix(values, counts, ordered, targets, labels)
    numeric_features = [name for name in features if name in numeric]
    if len(numeric_features) > 1:
        html += ('<details><summary>Numeric feature-to-feature associations</summary>'
                 + _matrix(rho, counts, numeric_features, numeric_features, labels) + '</details>')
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


# Fixed bins make a color mean the same number of pairs in every material and region.
_COUNT_BANDS = (
    (9, "1–9", "#c6dbef"), (49, "10–49", "#6baed6"), (199, "50–199", "#3182bd"),
    (999, "200–999", "#08519c"), (float("inf"), "1,000+", "#08254b"),
)


def _map_region(lat, lon):
    # These are longitude/latitude windows, not country classifications.
    if lon < -130 or lon >= 160:
        return "Pacific & Alaska", "160°E eastward across the date line to 130°W"
    if lon < -30:
        if lat >= 24:
            return "North America & North Atlantic", "130°W to 30°W, from 24°N northward"
        return "Caribbean, Central & South America", "130°W to 30°W, south of 24°N"
    if lon < 60:
        return "Europe, Africa & western Asia", "30°W to 60°E"
    return "Asia & Australia", "60°E to 160°E"


def _map_grid(left, top, width, height, scale):
    """A few labeled meridians and parallels in the basemap's degree coordinates."""
    step = next(deg for deg in (2, 5, 10, 20, 30, 45, 90) if width/4/deg <= 6)
    parts = ['<g stroke="#506472" stroke-opacity=".28" stroke-width=".55" stroke-dasharray="2.5 3">']
    labels = []
    west, east = left/4-180, (left+width)/4-180
    south, north = 90-(top+height)/4, 90-top/4
    for meridian in range(ceil(west/step)*step, ceil(east), step):
        x = (4*(meridian+180)-left)*scale
        if 21 < x < 618:
            lon = (meridian+180) % 360-180
            suffix = "W" if lon < 0 else "E" if lon > 0 else ""
            parts.append(f'<path d="M{x:.2f} 0v{height*scale:.2f}"/>')
            labels.append(f'<text x="{x+2:.2f}" y="{height*scale-4:.2f}">{abs(lon)}°{suffix}</text>')
    for lat in range(ceil(max(-90., south)/step)*step, ceil(min(90., north)), step):
        y = (4*(90-lat)-top)*scale
        if 12 < y < height*scale-18:
            suffix = "S" if lat < 0 else "N" if lat > 0 else ""
            parts.append(f'<path d="M0 {y:.2f}h640"/>')
            labels.append(f'<text x="3" y="{y-2:.2f}">{abs(lat)}°{suffix}</text>')
    return (''.join(parts) + '</g><g aria-hidden="true" fill="#384d56" stroke="white" '
            'stroke-width="2" paint-order="stroke">' + ''.join(labels) + '</g>')


def _region_panel(name, bounds, points, geography, opened):
    # Unwrap the Pacific panel so adjacent sites either side of 180° stay adjacent.
    xy = []
    for lat, lon, _ in points:
        if name == "Pacific & Alaska" and lon < 0:
            lon += 360
        xy.append((4*(lon+180), 4*(90-lat)))
    xs, ys = zip(*xy)
    dx, dy = max(xs)-min(xs), max(ys)-min(ys)
    width = max(96., 1.18*dx, 1.18*dy)
    height = max(width*.56, 1.18*dy)
    left, top = (max(xs)+min(xs)-width)/2, (max(ys)+min(ys)-height)/2
    # Draw markers in a constant 640-unit display frame, independent of quantity.
    scale = 640/width
    rows = sum(count for _, _, count in points)
    parts = [f'<details{opened}><summary>{escape(name)} · {rows:,} {"row" if rows == 1 else "rows"} · '
             f'{len(points):,} {"location" if len(points) == 1 else "locations"}</summary>',
             f'<small>Geographic window: {escape(bounds)}. View zooms to observed coordinates.</small>',
             f'<svg class="location-map" viewBox="0 0 640 {height*scale:.3f}" role="img" '
             f'aria-label="Map of modeling row counts by location in {escape(name)}">',
             f'<rect width="640" height="{height*scale:.3f}" fill="#e6f2f7"/>',
             f'<g transform="scale({scale:.8f}) translate({-left:.6f} {-top:.6f})">']
    for offset in (-1440, 0, 1440):
        if left < offset + 1440 and left + width > offset:
            parts.append(f'<use href="#{geography}" transform="translate({offset} 0)"/>')
    parts.extend(['</g>', _map_grid(left, top, width, height, scale)])
    table = []
    for (lat, lon, count), (x, y) in zip(points, xy):
        color = next(color for limit, _, color in _COUNT_BANDS if count <= limit)
        parts.append(f'<circle cx="{(x-left)*scale:.3f}" cy="{(y-top)*scale:.3f}" r="4" '
                     f'fill="{color}" stroke="#183447" stroke-width=".8">'
                     f'<title>{lat:g}°, {lon:g}° · {count:,} rows</title></circle>')
        table.append(f'<tr><td>{lat:g}°</td><td>{lon:g}°</td><td>{count:,}</td></tr>')
    parts.extend(['</svg><details><summary>Counts by coordinate</summary><div class="table-wrap"><table><thead>'
                  '<tr><th>Latitude</th><th>Longitude</th><th>Rows</th></tr></thead><tbody>',
                  ''.join(table), '</tbody></table></div></details></details>'])
    return ''.join(parts)


def _location_map(locations, total, surface):
    mapped = sum(locations.values())
    missing = total - mapped
    missing_label = "row lacks" if missing == 1 else "rows lack"
    site_label = "location" if len(locations) == 1 else "locations"
    caption = (f'<p>{mapped:,} of {total:,} modeling rows mapped to {len(locations):,} distinct {site_label}. '
               f'{missing:,} {missing_label} valid coordinates. Each row counts once across targets.</p>')
    if not mapped:
        return caption + '<p class="empty">No valid coordinates available for a map.</p>'
    geography = "location-basemap-" + str(surface).encode("utf-8").hex()
    parts = [caption, '<p><b>Eligible modeling rows per coordinate</b> · Marker color shows quantity. '
             'The same scale applies to every material and region.</p>',
             '<div aria-label="Color legend" style="display:flex;flex-wrap:wrap;gap:1em">']
    for _, label, color in _COUNT_BANDS:
        parts.append(f'<span><i aria-hidden="true" style="display:inline-block;width:.9em;height:.9em;'
                     f'background:{color};border:1px solid #183447;border-radius:50%"></i> {label}</span>')
    parts.extend(['</div><small>Geography from Natural Earth.</small>',
                  '<svg aria-hidden="true" style="position:absolute;width:0;height:0"><defs>',
                  f'<g id="{geography}"><path fill="#f2eee4" stroke="#98a59d" stroke-width=".5" '
                  f'vector-effect="non-scaling-stroke" fill-rule="evenodd" d="{LAND_PATH}"/>',
                  f'<path fill="none" stroke="#9ba39f" stroke-width=".55" vector-effect="non-scaling-stroke" '
                  f'd="{BOUNDARY_PATH}"/></g></defs></svg>'])
    regions = {}
    for (lat, lon), count in sorted(locations.items(), key=lambda item: (-item[1], item[0])):
        regions.setdefault(_map_region(lat, lon), []).append((lat, lon, count))
    by_total = sorted(regions.items(), key=lambda item: -sum(count for _, _, count in item[1]))
    for index, ((name, bounds), points) in enumerate(by_total):
        parts.append(_region_panel(name, bounds, points, geography, ' open' if index == 0 else ''))
    return ''.join(parts)


def _blank_values(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.isna()
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


def _surface_findings(surface, frame, clean, features, targets, coordinates, valid, numeric_features, labels):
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
        scope = f"{surface} · {labels.get(name, name)}"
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


def exploration_sections(surfaces, *, findings_by_surface=None, numeric_features=(), labels=None):
    """Each surface supplies its eligible table, feature names, target names and aligned coordinate rows."""
    labels = labels or {}
    headings, matrices, distributions, maps = [], [], [], []
    for surface, frame, features, targets, coords in surfaces:
        raw_coords = coords.reindex(index=frame.index, columns=["latitude", "longitude"])
        coords = raw_coords.apply(pd.to_numeric, errors="coerce")
        valid = coords.latitude.between(-90, 90) & coords.longitude.between(-180, 180)
        coords = coords.loc[valid].copy()
        coords.loc[coords.longitude.eq(180), "longitude"] = -180
        locations = coords.value_counts().to_dict()
        fields = [*features, *targets]
        clean = FeatureCleaner().fit_transform(frame[fields])
        for target in targets:
            clean[target] = pd.to_numeric(clean[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if findings_by_surface is not None and len(frame):
            findings_by_surface[surface] = _surface_findings(
                surface, frame, clean, features, targets, raw_coords, valid, numeric_features, labels)
        headings.append(f'{surface} · {len(frame):,} rows')
        matrices.append(_associations(clean, features, targets, labels))
        maps.append(_location_map(locations, len(frame), surface))
        groups = []
        for role, names in [('Target', targets), ('Feature', features)]:
            if not names:
                continue
            entries = [(labels.get(name, name), _distribution(labels.get(name, name), clean[name], role))
                       for name in names]
            groups.append((role, picker(role, entries, gallery=f'Compare all {role.lower()} distributions')))
        distributions.append(picker("Field type", groups) if len(groups) > 1 else
                             groups[0][1] if groups else '<p class="empty">No fields available.</p>')
    if len(headings) > 1:
        matrices = [picker("Pavement material", zip(headings, matrices))]
        distributions = [picker("Pavement material", zip(headings, distributions))]
        maps = [picker("Pavement material", zip(headings, maps))]
    empty = '<p class="empty">Modeling input rows are unavailable in this saved run.</p>'
    return (('<p>Feature-to-target associations on all eligible rows, before model weighting. Numeric cells show '
             'Spearman rank correlation (orange negative, teal positive). Categorical predictors use the unsigned '
             'correlation ratio. Hover for paired row counts. A dash indicates insufficient variation or support.</p>'
             + ''.join(matrices)) if matrices else empty,
            ''.join(distributions) or empty, ''.join(maps) or empty)
