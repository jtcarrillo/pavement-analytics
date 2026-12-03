"""Dashboard field names and target definitions from the run's source schemas."""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import re
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from .autorun import DEDUCT_HEADER, normalization_map
from .full import CANONICAL
from .io import read_json
from .original.distress import FAMILIES
from .security import SafeError, reject_links


@dataclass(frozen=True)
class TargetInfo:
    alias: str
    label: str
    description: str
    codes: tuple
    columns: tuple
    normalized_only: tuple = ()


class MaterialTargets(dict):
    """Target records keyed by internal column, with display names for input fields."""
    def __init__(self):
        super().__init__()
        self.field_labels = {}


def _json_if_present(path):
    reject_links(path)
    return read_json(path) if path.is_file() else {}


def _snapshot_headers(workspace, name, snapshot):
    # Reconstruct a trusted local archive path even after the run is moved.
    if (Path(snapshot).stem != Path(name).stem
            or not re.fullmatch(r"input_\d+\.(?:csv|tsv|xlsx|xlsm)", snapshot, re.I)):
        return []
    path = workspace / "originals" / snapshot
    reject_links(path)
    if not path.is_file():
        return []
    try:
        if path.suffix.lower() in {".xlsx", ".xlsm"}:
            from openpyxl import load_workbook
            book = load_workbook(path, read_only=True, data_only=True)
            try:
                return [str(cell).strip() for cell in next(book.worksheets[0].values, ())]
            finally:
                book.close()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [cell.strip() for cell in next(csv.reader(
                stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ","), [])]
    except (OSError, BadZipFile, ParseError, IndexError, KeyError, ValueError, csv.Error):
        # A partial historical archive can still show verified normalized columns.
        return []


def _source_headers(workspace, setup, full, used_sources):
    """Index original spellings by normalized input filename and header."""
    result = {}
    decisions = {record["original_filename"]: record.get("roles", {})
                 for record in setup.get("column_mapping", []) if isinstance(record, dict) and record.get("original_filename")}
    for source in setup.get("sources", []):
        if not isinstance(source, dict) or not source.get("normalized"):
            continue
        name = Path(source["normalized"]).name
        if name not in used_sources:
            continue
        original = source.get("normalization_mapping")
        if original is None and full:
            # Full runs made before header maps were saved still have immutable
            # local snapshots. Only read their first worksheet row or CSV header.
            roles = decisions.get(Path(source.get("original_path", "")).name, {})
            selected = {CANONICAL[role]: item["selected"] for role, item in roles.items()
                        if role in CANONICAL and item.get("selected")}
            snapshot = Path(source.get("snapshot", "")).name
            headers = _snapshot_headers(workspace, name, snapshot)
            rename = normalization_map(headers, selected) if headers else {}
            original = ({h: rename.get(h, h) for h in headers}
                        if headers else {raw: name for name, raw in selected.items()})
        result[name] = {normalized: raw for raw, normalized in (original or {}).items()}
    return result


def _read_deduct_coverage(path, grouping, sources, families, channels):
    reject_links(path)
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                endpoint = row.get("endpoint")
                if not row.get("source") or endpoint not in sources:
                    continue
                source = Path(row["source"]).name
                sources[endpoint].add(source)
                group = row.get(grouping)
                if endpoint != "end" or not group:
                    continue
                try:
                    exported, observed, missing = (json.loads(row.get(key) or "null") for key in
                                                   ("exported_channels", "observed_codes", "missing_codes"))
                except ValueError:
                    continue
                if not all(isinstance(values, list) for values in (exported, observed, missing)):
                    continue
                codes = observed + missing
                if not all(isinstance(c, str) and re.fullmatch(r"[0-9]{2}", c) for c in codes):
                    continue
                if grouping == "family":
                    families[group].update(codes)
                    target = f"fam_{group} deduct_end"
                else:
                    target = f"{group} deduct_total_end"
                channels[target].update((source, field) for field in exported
                                        if isinstance(field, str) and DEDUCT_HEADER.fullmatch(field))


def _full_coverage(model_root, material):
    """Index the exported endpoint columns for both families and individual codes."""
    sources = {"start": set(), "end": set()}
    families, channels = defaultdict(set), defaultdict(set)
    for grouping in ("family", "code"):
        path = model_root.parent / "05_targets" / f"{material}_{grouping}_target_coverage.csv"
        _read_deduct_coverage(path, grouping, sources, families, channels)
    if not all(sources.values()):
        # The rate can exist even when there are no family coverage rows.
        pairs = model_root.parent / "02_pairs" / (material + ".csv")
        reject_links(pairs)
        if pairs.is_file() and pairs.stat().st_size:
            import pandas as pd
            cols = {"_source_file_start", "_source_file_end"}
            for chunk in pd.read_csv(pairs, usecols=lambda c: c in cols, chunksize=50000,
                                     dtype=str, keep_default_na=False):
                for column in chunk:
                    sources[column.rsplit("_", 1)[1]].update(Path(s).name for s in chunk[column].unique() if s)
    return sources, families, channels


def _study_sources(model_root):
    path = model_root / "dataset.csv"
    reject_links(path)
    sources = defaultdict(set)
    if path.is_file() and path.stat().st_size:
        import pandas as pd
        for frame in pd.read_csv(path, usecols=lambda c: c in {"_source_file", "material"},
                                 dtype=str, keep_default_na=False, chunksize=50000):
            if {"_source_file", "material"} <= set(frame):
                for material, block in frame.groupby("material"):
                    sources[material].update(Path(s).name for s in block["_source_file"].unique())
    return sources


def _family_name(family):
    return " ".join(word.upper() if word.lower() in {"pcc", "ac", "apc"} else word
                    for word in family.split("_"))


def target_catalog(model_root, summaries, *, full=False, features_by_material=None):
    """Read provenance once, and build a material-specific target dictionary."""
    model_root = Path(model_root)
    by_material = defaultdict(list)
    for summary in summaries:
        material, target = summary.get("material"), summary.get("target")
        if (not isinstance(material, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", material)
                or not isinstance(target, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", target)):
            raise SafeError("INVALID_REPORT_TASK")
        by_material[material].append(summary)
    if not by_material:
        return {}

    # Standalone model folders can be placed anywhere. Only look for private
    # setup metadata in the workspace layout of the originating command.
    workspace = model_root.parent.parent if full else model_root.parent
    setup, families, coverage, study_sources = {}, {}, {}, {}
    if full and model_root.parent.name == "pipeline" and model_root.name == "09_local_models":
        coverage = {m: _full_coverage(model_root, m) for m in by_material}
        setup = _json_if_present(workspace / "full_setup_report.json")
        config = _json_if_present(workspace / "full_config.json")
        if config:
            families = (_json_if_present(workspace / "profiles" / "families.json")
                        if config.get("families") else FAMILIES)
    elif not full and model_root.name == "results":
        marker = model_root / "study_audit.json"
        reject_links(marker)
        if marker.is_file():
            setup = _json_if_present(workspace / "setup_report.json")
            families = setup.get("deduct_families", {})
            study_sources = _study_sources(model_root) if setup.get("sources") else {}
    used_sources = {source for endpoints, _, _ in coverage.values()
                    for sources in endpoints.values() for source in sources}
    used_sources.update(source for material in by_material for source in study_sources.get(material, ()))
    headers = _source_headers(workspace, setup, full, used_sources)

    catalog = {}
    for material, rows in by_material.items():
        entries = catalog[material] = MaterialTargets()
        endpoints, covered_families, channels = coverage.get(material, ({}, {}, {}))
        sources = (set().union(*endpoints.values()) if full else study_sources.get(material, ()))
        aliases = defaultdict(set)
        for source in sources:
            for normalized, raw in headers.get(source, {}).items():
                aliases[normalized].add(raw)
        for normalized, names in aliases.items():
            entries.field_labels[normalized] = " / ".join(sorted(names))
        for endpoint, source_files in endpoints.items():
            fields = defaultdict(set)
            for source in source_files:
                for normalized, raw in headers.get(source, {}).items():
                    fields[normalized].add(raw)
            entries.field_labels.update({name + "_" + endpoint: " / ".join(sorted(raw)) + f" ({endpoint})"
                                         for name, raw in fields.items()})
        for row in rows:
            alias = row["target"]
            original = row.get("original_target")
            target = original if isinstance(original, str) and original else alias
            if target == "DetRatePerYear":
                columns = sorted(aliases["PCI"] | aliases["Date"])
                entries[target] = TargetInfo(alias, target, "Signed annual PCI change. Ending PCI minus starting PCI, "
                    "multiplied by 365 and divided by elapsed days. Negative values mean deterioration.",
                    (), tuple(columns), tuple(name for name in ("PCI", "Date") if not aliases[name]))
                continue
            family_match = re.fullmatch(r"fam_(.+) deduct_end", target) if full else re.fullmatch(r"level_(.+)", target)
            code_match = re.fullmatch(r"([0-9]{2}) deduct_total_end", target) if full else None
            if code_match:
                code = code_match.group(1)
                codes = (code,)
                label = f"{code} deduct · individual code"
                description = (f"Ending inspection deduct points for code {code}, summed across its exported "
                               "severity columns. The target is missing when the export has no deduct column for this code.")
            elif family_match:
                family = family_match.group(1)
                codes = tuple(sorted(covered_families.get(family, families.get(family, ()))))
                name = _family_name(family)
                label = (" / ".join(codes) + " deduct · " if codes else "") + name
                if full:
                    description = (f"Ending inspection sum for the {name} family. An export with some listed codes "
                                   "contributes their subtotal. The target is missing when it exports none.")
                    prefix = " / ".join(codes) + " " if codes else ""
                    for measure in ("deduct", "density"):
                        for endpoint in ("start", "end", "delta"):
                            field = f"fam_{family} {measure}_{endpoint}"
                            entries.field_labels[field] = f"{prefix}{measure} · {name} ({endpoint})"
                else:
                    description = (f"Sum of exported {name} deduct points at the inspection, across "
                                   "the listed codes and their recorded severities. Coverage can differ between exports.")
            else:
                entries[target] = TargetInfo(alias, target, "See the saved target definition for this run.", (), ())
                continue
            if not full:
                selected = {(source, normalized) for source in sources for normalized in headers.get(source, {})
                            if (m := DEDUCT_HEADER.fullmatch(normalized)) and m.group(1) in codes}
            else:
                selected = channels.get(target, ())
            originals, normalized_only = set(), set()
            for source, normalized in selected:
                raw = headers.get(source, {}).get(normalized)
                if raw is None:
                    normalized_only.add(normalized)
                else:
                    originals.add(raw)
            entries[target] = TargetInfo(alias, label, description, codes, tuple(sorted(originals)),
                                         tuple(sorted(normalized_only)))
        if features_by_material is not None:
            features = set(features_by_material.get(material, ()))
            entries.field_labels = {k: v for k, v in entries.field_labels.items() if k in features}
    return catalog


def target_labels(catalog_for_material):
    labels = dict(getattr(catalog_for_material, "field_labels", {}))
    for target, item in catalog_for_material.items():
        labels[target] = labels[item.alias] = item.label
    return labels


def target_dictionary_html(catalog_for_material):
    if not catalog_for_material:
        return '<p class="empty">No targets were recorded for this material.</p>'
    rows = []
    for target, item in catalog_for_material.items():
        columns = ", ".join(item.columns)
        if item.normalized_only:
            fallback = "Normalized names only: " + ", ".join(item.normalized_only)
            columns = (columns + ". " if columns else "") + fallback
        cells = [item.label, item.description, columns or "No source headers recorded for this material and target.", target]
        rows.append("<tr>" + "".join("<td>" + escape(cell) + "</td>" for cell in cells) + "</tr>")
    note = ('<p>Families group codes by a shared damage mechanism or reporting category. '
            'The original inspection columns show the channels recorded for this material. '
            'L, M and H identify low, medium and high severity. A bare code has no severity suffix.</p>'
            if any(item.codes for item in catalog_for_material.values()) else '')
    if any(re.fullmatch(r"(?:fam_.+ deduct_end|[0-9]{2} deduct_total_end)", key)
           for key in catalog_for_material):
        note += ('<p>Each code total adds the exported deduct points with no extra severity multiplier. '
                 'For example, 2 low, 3 medium and 5 high deduct points give 10. Blanks in exported channels '
                 'count as zero. When one export covers several materials, a shared column can therefore '
                 'produce a zero for a material on which that distress was never recorded. '
                 'A positive unsuffixed value can supply the code total on its own. '
                 'If it and a severity column are both positive for the same code at either inspection, '
                 'the pipeline quarantines the whole pair. It also quarantines pairs containing malformed '
                 'deduct values or values outside 0–100.</p>')
    if any(re.fullmatch(r"[0-9]{2} deduct_total_end", key) for key in catalog_for_material):
        note += ('<p>Individual-code and family outcomes are stored in separate modeling datasets. '
                 'Each model predicts one outcome. The predictor lists exclude end-inspection deducts '
                 'and changes in deducts, including the components of each family total.</p>')
    return (note + '<div class="table-wrap"><table><thead><tr><th>Target and deduct codes</th><th>Definition</th>'
            '<th>Original inspection columns</th><th>Modeling column</th></tr></thead><tbody>' +
            "".join(rows) + "</tbody></table></div>")
