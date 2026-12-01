"""Translate saved audit codes into aggregate, identity-free dashboard findings."""
from __future__ import annotations

import re
from numbers import Integral


# The stage log and warning message may contain paths, source names or raw inputs.
# Keep only the known stages, standardized codes, and measured counts in the report.
_STAGE = re.compile(r"01_split|05_fit_curves|07_partitions|08_model_backend|09_local_models|10_report|11_qualification|"
                    r"(?:02_pairs|03_location_rate|04_climate|05_targets|06_pci|07_modeling)_(?:PCC|APC|AC_AAC_ACC)")
_PIPELINE = {
    "FIRST_WORKSHEET_ONLY": ("Additional input worksheets ignored", ""),
    "INPUT_EXCLUDED": ("Input inspections excluded", "inspections"),
    "SECTION_ID_REUSED": ("Section IDs shared across source files", "section IDs"),
    "EMPTY_SURFACE": ("No eligible inspections for surface", ""),
    "MISSING_CONSTRUCTION_FLAG": ("Construction flag unavailable", ""),
    "PCI_INCREASE_SKIPPED": ("PCI increases skipped during pairing", "transitions"),
    "EQUAL_PCI_COLLAPSED": ("Equal PCI inspections collapsed", "inspections"),
    "SAME_DAY_PAIR_SKIPPED": ("Nonpositive inspection intervals skipped", "intervals"),
    "NO_PAIRS": ("No eligible inspection pairs", ""),
    "MISSING_LOCATION": ("Pairs without valid coordinates", "pairs"),
    "CLIMATE_SKIPPED": ("Climate enrichment disabled", ""),
    "CLIMATE_WINDOW_TRUNCATED": ("Interval exceeds climate download window", "intervals"),
    "CLIMATE_MISSING": ("Missing climate observations", "pairs"),
    "CLIMATE_SPARSE": ("Climate fields at least 50% missing", "fields"),
    "CLIMATE_GRID_SNAPPED": ("Coordinates matched to nearby climate grid cells", ""),
    "CLIMATE_FALLBACK": ("Coarser fallback climate data used", ""),
    "DEDUCT_SCHEMA_FALLBACK": ("Source deduct schema unavailable", ""),
    "PARTIAL_FAMILY_EXPORT": ("Partial deduct-family exports", "family/endpoint observations"),
    "NO_DISTRESS_COLUMNS": ("No raw distress fields", ""),
    "AMBIGUOUS_DEDUCT_REPRESENTATION": ("Conflicting deduct representations quarantined", "pairs"),
    "DISTRESS_ZERO_FILLED": ("Blank distress cells filled with zero", "cells"),
    "INVALID_DISTRESS": ("Pairs quarantined for invalid distress values", "pairs"),
    "RARE_DISTRESS": ("Distress series with limited coverage", "series"),
    "PCI_UNAVAILABLE": ("Recomputed PCI unavailable", ""),
    "PCI_EXPORT_GAP": ("Missing deduct evidence for recorded PCI", "endpoint rows"),
    "PCI_DISAGREEMENT": ("Recomputed PCI error exceeded the configured tolerance", ""),
    "AUTOTARGET_OVERRIDE": ("Legacy target list superseded by configured sweep", ""),
    "MODEL_ROWS_EXCLUDED": ("Pairs excluded for interval or group validity", "pairs"),
    "RUN_FITTED_CURVE_FEATURES_EXCLUDED": ("Predictors derived from fitted curves excluded", "fields"),
    "TOO_FEW_GROUPS": ("Too few groups for configured validation", ""),
    "NO_FEATURES": ("No varying predictors available", ""),
    "SMALL_MODEL_DATASET": ("Small modeling population", "pairs"),
    "CONSTANT_OR_UNOBSERVED_TARGET": ("Target has fewer than two observed values", ""),
    "SPARSE_TARGET": ("Target at least 95% zero", ""),
    "SPARSE_FEATURES": ("Retained features at least 50% missing", "fields"),
    "RETIRED_BACKEND_IGNORED": ("Retired model backend setting ignored", ""),
    "STAGE_NOTICES": ("Warnings or errors reported by a stage", "notices"),
}
_REJECTIONS = {
    "invalid_date": "Invalid inspection date", "missing_or_invalid_date": "Missing or invalid inspection date",
    "before_cutoff": "Inspection before the date cutoff", "missing_section": "Missing section ID",
    "missing_section_id": "Missing section ID", "missing_group": "Missing group ID",
    "unknown_surface": "Unrecognized surface", "unselected_surface": "Surface outside the selected set",
    "invalid_pci": "PCI missing, nonnumeric or outside 0–100",
    "duplicate_inspection_collapsed": "Duplicate inspections collapsed",
    "conflicting_inspection": "Conflicting inspection records",
}
_CLIMATE = {
    "invalid_existing_features": "Missing or nonfinite supplied climate values",
    "invalid_inspection_date": "Inspection date invalid for climate lookup",
    "window_before_era5_coverage": "Climate window before ERA5 coverage",
    "missing_location": "Missing location for climate lookup",
    "era5_request_failed": "ERA5 request failed",
    "not_processed_after_era5_error": "Climate lookup interrupted by an ERA5 failure",
    "incomplete_hourly_coverage": "Incomplete hourly climate coverage",
}
_TARGET = {"family_not_exported": "Deduct family missing from source export",
           "invalid_family_value": "Missing or invalid family deduct value",
           "ambiguous_family_representation": "Conflicting graded and ungraded deducts",
           "all_zero_export_gap": "All-zero deduct export inconsistent with PCI"}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _count(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) and value >= 0 else None


def safe_stages(report):
    return {stage: status for stage, data in _dict(report.get("stages")).items()
            if isinstance(stage, str) and _STAGE.fullmatch(stage)
            and (status := _dict(data).get("status")) in ("completed", "complete", "skipped", "running",
                                                          "failed", "interrupted")}


def full_audit_details(report):
    """Extract only safe evidence from original-pipeline run_report.json."""
    stages = _dict(report.get("stages"))
    reasons = _dict(_dict(_dict(stages.get("01_split")).get("stats")).get("exclusion_reasons"))
    details = {"input_rejections": {key: _count(reasons[key]) for key in _REJECTIONS if key in reasons}}
    notices = report.get("warnings")
    if isinstance(notices, list):
        details["pipeline_warnings"] = []
        for notice in notices:
            if not isinstance(notice, dict):
                continue
            stage = notice.get("stage")
            code = notice.get("code")
            details["pipeline_warnings"].append({
                "stage": stage if isinstance(stage, str) and _STAGE.fullmatch(stage) else "Pipeline",
                "code": code if isinstance(code, str) and code in _PIPELINE else "OTHER_WARNING",
                "count": _count(notice.get("count")),
            })
    return details


def audit_findings(audit):
    """Return (severity, scope, issue, count, unit, detail) tuples from recorded observations."""
    result = []
    audit = _dict(audit)
    full = audit.get("task_mode") == "original_pipeline"
    observations = _dict(audit.get("observations"))
    climate = _dict(audit.get("climate"))
    counts = _dict(climate.get("counts"))
    reasons = _dict(audit.get("input_rejections") if full else observations.get("rejected_reasons"))
    rejected_detail = "See 01_split/rejected_rows.csv." if full else "See rejected_rows.csv."
    for key, label in _REJECTIONS.items():
        if _count(reasons.get(key)):
            result.append(("Warning", "Inspection intake", label, int(reasons[key]), "inspections", rejected_detail))
    notices = audit.get("pipeline_warnings")
    warnings = notices if isinstance(notices, list) else []
    reported = set()
    for notice in warnings:
        notice = _dict(notice)
        code = notice.get("code")
        stage = notice.get("stage")
        code = code if isinstance(code, str) and code in _PIPELINE else "OTHER_WARNING"
        scope = stage if isinstance(stage, str) and _STAGE.fullmatch(stage) else "Pipeline"
        reported.add(code)
        if code == "INPUT_EXCLUDED" and any(_count(reasons.get(k)) for k in _REJECTIONS):
            continue
        label, unit = _PIPELINE.get(code, ("Other pipeline warning", ""))
        result.append(("Warning", scope, label, _count(notice.get("count")), unit, "See warnings.csv."))
    rejected = _count(_dict(observations.get("accounting")).get("rejected_rows"))
    if rejected and not any(_count(reasons.get(k)) for k in _REJECTIONS) and "INPUT_EXCLUDED" not in reported:
        result.append(("Warning", "Inspection intake", "Input inspections excluded", rejected, "inspections", rejected_detail))
    for stage, status in _dict(audit.get("stages")).items():
        if isinstance(stage, str) and _STAGE.fullmatch(stage) and status in ("failed", "interrupted"):
            result.append(("Error", stage, "Stage " + status, None, "", "See run_report.json and the stage log."))
    if full:
        total, covered = _count(climate.get("rows")), _count(climate.get("rows_with_climate"))
        # Old full reports also used zero coverage when climate was disabled.
        if (total and covered is not None and 0 < covered < total
                and reported.isdisjoint({"CLIMATE_MISSING", "CLIMATE_SKIPPED"})):
            result.append(("Warning", "Climate", "Missing climate observations", total - covered, "pairs",
                           "See the 04_climate coverage table."))
        return result
    for key, label, unit in [
        ("invalid_pci_rows_retained", "Inspections retained with invalid PCI", "inspections"),
        ("blank_deduct_cells", "Blank exported deduct values", "cells"),
        ("zero_filled_deduct_cells", "Blank deduct values filled with zero", "cells"),
        ("export_gap_rows", "Deduct export gaps", "inspections"),
    ]:
        if _count(observations.get(key)):
            result.append(("Warning", "Inspection intake", label, int(observations[key]), unit, "See observation_audit.json."))
    predictors = audit.get("predictors")
    for record in predictors if isinstance(predictors, list) else []:
        record = _dict(record)
        name, count = record.get("column"), _count(record.get("invalid_rows"))
        if (isinstance(name, str) and record.get("disposition") in ("KEEP", "DROP_ALL_MISSING")
                and record.get("kind") in ("numeric", "boolean") and count):
            result.append(("Warning", name, "Invalid covariate values converted to missing", count,
                           "inspections", "See covariate_audit.csv."))
    targets = observations.get("targets")
    for item in targets if isinstance(targets, list) else []:
        item = _dict(item)
        surface, target = item.get("material"), item.get("target")
        if not isinstance(surface, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", surface):
            continue
        if not isinstance(target, str) or not re.fullmatch(r"level_[A-Za-z0-9_]+", target):
            continue
        for key, label in _TARGET.items():
            n = _count(_dict(item.get("reasons")).get(key))
            if n:
                result.append(("Warning", f"{surface} · {target}", label, n, "inspections", "See observation_audit.json."))
    for key, label in _CLIMATE.items():
        n = _count(counts.get(key))
        if n:
            severity = "Error" if key in {"era5_request_failed", "not_processed_after_era5_error"} else "Warning"
            result.append((severity, "Climate", label, n, "inspections", "See climate_rows.csv."))
    if not any(_count(counts.get(k)) for k in _CLIMATE) and _count(audit.get("excluded_climate_rows")):
        result.append(("Warning", "Climate", "Inspections excluded for climate coverage",
                       int(audit["excluded_climate_rows"]), "inspections", "See climate_audit.json."))
    return result
