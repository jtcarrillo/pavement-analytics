"""Compare pavement targets after every original curation stage has completed.

This adapter consumes the original feature audit and shared partition plan. It
does not re-derive climate, PCI, distress families, or inspection eligibility.
"""
from __future__ import annotations

import hashlib
import json
import os
from itertools import chain
from pathlib import Path
import re
import tempfile
import uuid
from urllib.parse import quote

import numpy as np
import pandas as pd

from .io import read_json, write_json
from .security import Boundary, SafeError, disjoint, reject_links, source_root
from .study_modeling import search_levels
from .study_reporting import build_study_report
from .model_runtime import model_options, fit_budget, check_budget
from .model_tasks import task_key, verified_task
from .rate_diagnostics import rate_interval_diagnostics
from .report_audits import full_audit_details, safe_stages


def _read(path: Path) -> pd.DataFrame:
    reject_links(path)
    if not path.is_file():
        raise SafeError("FULL_MODEL_STAGE_OUTPUT_MISSING")
    try:
        # Group identifiers such as 001 must survive each handoff unchanged.
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise SafeError("FULL_MODEL_STAGE_OUTPUT_EMPTY") from None


def target_alias(target: str) -> str:
    if target == "DetRatePerYear":
        return target
    match = re.fullmatch(r"fam_([A-Za-z0-9_]+) deduct_end", target)
    if match:
        return "level_" + match.group(1)
    code = re.fullmatch(r"([0-9]+) deduct_total_end", target)
    if code:
        return "code_" + code.group(1)
    return "target_" + hashlib.sha256(target.encode()).hexdigest()[:20]


def _feature_guard(name: str, targets: list[str]) -> None:
    """Check the original audit cannot accidentally admit an endpoint outcome."""
    if (name in targets or name in {"delta_days", "DetRatePerYear", "row_id", "group_id"}
            or name.startswith("level_") or re.fullmatch(r"code_[0-9]+", name)
            or name.startswith(("partition_", "_source_", "_pipeline_", "delta_", "export_gap_", "pci_diff_"))
            or name.endswith(("_end", "_delta"))
            or re.search(r" (emerged|regressed|resolved|persistent)$", name)
            or re.match(r"^(IntervalStart|IntervalEnd|IntervalYears|DataSource|SnapDistance)(_|$)", name)):
        raise SafeError("UNSAFE_ORIGINAL_MODEL_FEATURE")


def _header(path: Path) -> list[str]:
    reject_links(path)
    if not path.is_file():
        return []
    try:
        return list(pd.read_csv(path, nrows=0).columns)
    except pd.errors.EmptyDataError:
        return []


def _climate_columns(pipeline_out: Path, surface: str, features: list[str]) -> list[str]:
    before = set(_header(pipeline_out / "03_location_rate" / f"{surface}.csv"))
    after = set(_header(pipeline_out / "04_climate" / f"{surface}.csv"))
    return [name for name in features if name in after - before]


def _validate_partitions(plan: pd.DataFrame) -> pd.DataFrame:
    required = {"group_id", "partition", "fold", "planned_folds"}
    if not required <= set(plan) or plan.group_id.duplicated().any() or plan.group_id.str.strip().eq("").any():
        raise SafeError("FULL_MODEL_SHARED_PARTITIONS_INVALID")
    if not plan.partition.isin(["development", "holdout"]).all():
        raise SafeError("FULL_MODEL_SHARED_PARTITIONS_INVALID")
    for column in ("fold", "planned_folds"):
        values = pd.to_numeric(plan[column], errors="coerce")
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise SafeError("FULL_MODEL_SHARED_PARTITIONS_INVALID")
        plan[column] = values.astype(int)
    if (not plan.loc[plan.partition.eq("holdout"), "fold"].eq(-1).all()
            or not plan.loc[plan.partition.eq("development"), "fold"].ge(0).all()
            or (len(plan) and (plan.planned_folds.nunique() != 1 or plan.planned_folds.iloc[0] < 2))):
        raise SafeError("FULL_MODEL_SHARED_PARTITIONS_INVALID")
    return plan


def _stage_stats(report: dict, name: str) -> dict:
    value = report.get("stages", {}).get(name, {}).get("stats", {})
    return value if isinstance(value, dict) else {}


def _target_metadata(original_target):
    if original_target == "DetRatePerYear":
        return {"target_kind": "signed_pci_rate", "target_units": "PCI points/year"}
    return {"target_kind": "deduct_total", "target_units": "deduct points"}


def _digest(records):
    digest = hashlib.sha256()
    for record in records:
        line = json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        digest.update(line.encode("utf-8") + b"\n")
    return digest.hexdigest()


def _rate_benchmark(pipeline_out, surface, table, features, plan, cfg):
    """Fingerprint the evaluation inputs independently of CSV row order and model code."""
    curated = pipeline_out / "06_curated" / (surface + ".csv")
    keys = ["_source_file_start", "_source_file_end", "SectionUniqueID", "start_date", "end_date"]
    setup = pipeline_out.parent / "full_setup_report.json"
    reject_links(setup)
    source_names = {}
    if setup.is_file():
        source_names = {Path(item["normalized"]).name: Path(item["original_path"]).name
                        for item in read_json(setup)["sources"]}
    pair_ids = pd.Series("", index=table.index, dtype=str)
    if set(keys) <= set(_header(curated)) and "_pipeline_model_row" in table:
        identities = pd.read_csv(curated, usecols=keys, dtype=str, keep_default_na=False)
        positions = pd.to_numeric(table["_pipeline_model_row"], errors="coerce")
        for index, position in positions.items():
            if pd.isna(position) or not float(position).is_integer() or not 0 <= position < len(identities):
                continue
            start, end, section, first, last = identities.loc[int(position), keys]
            if all((start, end, section, first, last)):
                pair_ids.loc[index] = _digest([[surface, source_names.get(start, start),
                                                source_names.get(end, end), section, first, last]])
    pair_ids.loc[pair_ids.duplicated(keep=False)] = ""
    splits = plan.set_index("group_id")
    folds = table.group_id.map(splits.fold)
    roles = table.group_id.map(splits.partition)
    valid = np.isfinite(table.DetRatePerYear)
    records = []
    for role in ("development", "holdout"):
        selected = pair_ids.loc[valid & roles.eq(role)].sort_values()
        count = len(selected)
        status = "no_eligible_rows" if count == 0 else "ready" if selected.ne("").all() else "identity_unavailable"
        hashes = {key: None for key in ("pair_ids_sha256", "outcomes_weights_sha256", "group_folds_sha256", "features_sha256")}
        if status == "ready":
            idx = selected.index
            groups = table.loc[idx, "group_id"]
            if cfg.get("airfield_col", "_source_file_start") == "_source_file_start":
                groups = groups.map(lambda group: source_names.get(group, group))
            hashes["pair_ids_sha256"] = _digest(selected)
            hashes["outcomes_weights_sha256"] = _digest(zip(selected, table.loc[idx, "DetRatePerYear"].astype(float),
                                                              table.loc[idx, "delta_days"].astype(float)))
            hashes["group_folds_sha256"] = _digest(zip(selected, groups, folds.loc[idx].astype(int)))
            feature_rows = table.loc[idx, features].itertuples(index=False, name=None)
            feature_records = ([key, *[None if pd.isna(value) else str(value) for value in values]]
                               for key, values in zip(selected, feature_rows))
            hashes["features_sha256"] = _digest(chain([features], feature_records))
        records.append({"material": surface, "partition": role, "eligible_rows": count,
                        "identity_status": status, **hashes})
    return pair_ids, records


def _slot_without_features(table, target, original_target):
    metadata = _target_metadata(original_target)
    signed = metadata["target_kind"] == "signed_pci_rate"
    valid = np.isfinite(table[target])
    return {**metadata, "target": target, "original_target": original_target, "status": "no_features",
            "candidate": None, "valid_target_rows": int(valid.sum()),
            "valid_target_groups": int(table.loc[valid, "group_id"].nunique()),
            "excluded_missing_target": int((~valid).sum()), "importance_reliable": False,
            "nonzero_fraction": float(table.loc[valid, target].ne(0).mean()) if valid.any() else None,
            "selection_metric": "mean_interval_weighted_cv_RMSE" if signed else "mean_interval_weighted_cv_MAE", "weight_column": "delta_days"}


def _dataset(folder, surface, plan, fallback_targets=()):
    table = _read(folder / f"{surface}.csv")
    audit = _read(folder / f"{surface}_feature_audit.csv")
    if not {"column", "disposition"} <= set(audit) or audit.column.duplicated().any():
        raise SafeError("FULL_MODEL_FEATURE_AUDIT_INVALID")
    targets = audit.loc[audit.disposition.eq("TARGET"), "column"].tolist()
    targets = targets or list(fallback_targets)
    features = audit.loc[audit.disposition.eq("KEEP"), "column"].tolist()
    if not set([*targets, *features, "partition_airfield", "delta_days"]) <= set(table):
        raise SafeError("FULL_MODEL_FEATURE_AUDIT_MISMATCH")
    for feature in features:
        _feature_guard(feature, targets)
    table["group_id"] = table.partition_airfield.astype(str)
    if table.group_id.str.strip().eq("").any() or not set(table.group_id) <= set(plan.group_id):
        raise SafeError("FULL_MODEL_GROUP_NOT_IN_SHARED_PLAN")
    if "partition_fold" in table:
        observed = pd.to_numeric(table.partition_fold, errors="coerce")
        expected = table.group_id.map(plan.set_index("group_id").fold)
        if not observed.eq(expected).all():
            raise SafeError("FULL_MODEL_PARTITION_ASSIGNMENT_MISMATCH")
    table["delta_days"] = pd.to_numeric(table.delta_days, errors="coerce")
    if not np.isfinite(table.delta_days).all() or table.delta_days.le(0).any():
        raise SafeError("FULL_MODEL_INTERVAL_WEIGHTS_INVALID")
    return table, features, targets


def _check_shared_dataset(primary, individual, features, code_features):
    # A single row map and a single group/fold plan serve both target datasets.
    shared = ["_pipeline_model_row", "partition_airfield", "partition_section", "partition_fold", "delta_days", *features]
    if "partition_original_airfield" in primary or "partition_original_airfield" in individual:
        shared.append("partition_original_airfield")
    if (features != code_features or not set(shared) <= set(primary) & set(individual)
            or primary["_pipeline_model_row"].eq("").any() or primary["_pipeline_model_row"].duplicated().any()
            or any(not primary[col].equals(individual[col]) for col in shared)):
        raise SafeError("FULL_MODEL_TARGET_DATASET_ROWS_OR_FEATURES_MISMATCH")


def run_full_models(pipeline_out: Path, pipeline_report: dict, cfg: dict,
                    out: Path | None = None, *, progress=None) -> tuple[list[dict], dict, list[Path]]:
    """Run the local target sweep; return summaries, report audit, and artifacts.

    The shared plan must already have been written by original stage 07. The
    original stage artifacts remain unchanged. Partial failures are retained
    separately, so a verified original-pipeline resume can retry this stage.
    """
    pipeline_out = Path(pipeline_out)
    out = Path(out) if out is not None else pipeline_out / "09_local_models"
    reject_links(pipeline_out)
    reject_links(out)
    if out.exists():
        raise SafeError("FULL_MODEL_OUTPUT_EXISTS_USE_VERIFIED_RESUME")
    Boundary.create(source_root(), out.parent)
    plan = _validate_partitions(_read(pipeline_out / "07_modeling" / "partitions.csv"))
    surfaces = cfg.get("surfaces", ["PCC", "APC", "AC_AAC_ACC"])
    if (not isinstance(surfaces, list) or len(set(surfaces)) != len(surfaces)
            or any(s not in {"PCC", "APC", "AC_AAC_ACC"} for s in surfaces)):
        raise SafeError("FULL_MODEL_SURFACES_INVALID")
    prepared, target_map, rows, next_row = [], [], [], 0
    benchmark = []
    options = model_options(cfg.get("local_model_options"))
    all_features, all_climate = set(), set()
    for surface in surfaces:
        folder = pipeline_out / "07_modeling" / "partitioned"
        stage = _stage_stats(pipeline_report, "07_modeling_" + surface)
        declared_individual = stage.get("individual_targets", [])
        if not (folder / f"{surface}.csv").is_file():
            raise SafeError("FULL_MODEL_PARTITIONED_TABLE_REQUIRED")
        fallback = [name for name in stage.get("targets", {}) if name not in declared_individual]
        table, features, targets = _dataset(folder, surface, plan, fallback)
        climate = _climate_columns(pipeline_out, surface, features)
        datasets = [("family", table, targets)]
        individual_folder = folder / "individual"
        if declared_individual or (individual_folder / f"{surface}.csv").is_file():
            individual, code_features, code_targets = _dataset(individual_folder, surface, plan)
            if ("individual_targets" in stage and set(code_targets) != set(declared_individual)
                    or not all(re.fullmatch(r"[0-9]+ deduct_total_end", name) for name in code_targets)
                    or set(code_targets) & set(table) or set(targets) & set(individual)):
                raise SafeError("FULL_MODEL_TARGET_DATASET_MISMATCH")
            _check_shared_dataset(table, individual, features, code_features)
            datasets.append(("individual", individual, code_targets))
        row_ids = np.arange(next_row, next_row + len(table), dtype=int)
        next_row += len(table)
        pair_ids = None
        for dataset, source, outcomes in datasets:
            source["row_id"] = row_ids
            aliases = {}
            for target in outcomes:
                alias = target_alias(target)
                if alias in aliases or (alias in source and alias != target):
                    raise SafeError("FULL_MODEL_TARGET_ALIAS_COLLISION")
                aliases[alias] = target
                source[alias] = pd.to_numeric(source[target], errors="coerce")
                target_map.append({"material": surface, "target": alias, "original_target": target,
                                   "target_dataset": dataset, **_target_metadata(target)})
            if "DetRatePerYear" in aliases:
                pair_ids, evidence = _rate_benchmark(pipeline_out, surface, source, features, plan, cfg)
                benchmark.extend(evidence)
            prepared.append((surface, dataset, source, features, climate, aliases))
        curated_rows = table.get("_pipeline_model_row", pd.Series(None, index=table.index, dtype=object))
        for position, row_id in enumerate(row_ids):
            rows.append({"row_id": int(row_id), "material": surface, "model_csv_row": position + 2,
                         "curated_row": curated_rows.iloc[position],
                         "pair_id": pair_ids.iloc[position] if pair_ids is not None else ""})
        all_features.update(features)
        all_climate.update(climate)
    kinds = [entry["target_kind"] for entry in target_map]
    by_kind = {kind: fit_budget(int(plan.planned_folds.iloc[0]), options, target_kind=kind)
               for kind in sorted(set(kinds))}
    budget = {"tasks": len(kinds), "per_target_kind": by_kind,
              "fit_calls_upper_bound": sum(by_kind[k]["fit_calls_upper_bound"] for k in kinds),
              "native_fits_upper_bound": sum(by_kind[k]["native_fits_upper_bound"] for k in kinds)}
    if "deduct_total" in by_kind:
        budget["per_task_upper_bound"] = by_kind["deduct_total"]
    write_json(pipeline_out/"model_fit_budget.json", budget)
    check_budget(budget, options)
    staging = Path(tempfile.mkdtemp(prefix=".full-models-", dir=out.parent))
    try:
        write_json(staging/"model_fit_budget.json", budget)
        plan.to_csv(staging / "partitions.csv", index=False)
        pd.DataFrame(target_map, columns=["material", "target", "original_target", "target_kind", "target_units", "target_dataset"]).to_csv(staging / "target_map.csv", index=False)
        if benchmark:
            pd.DataFrame(benchmark).to_csv(staging / "rate_benchmark.csv", index=False)
        pd.DataFrame(rows, columns=["row_id", "material", "model_csv_row", "curated_row", "pair_id"]).to_csv(staging / "row_map.csv", index=False)
        summaries = []
        interval_diagnostics = []
        for surface, dataset, table, features, climate, aliases in prepared:
            material_dir = staging / "materials" / surface
            if dataset == "family":
                material_dir.mkdir(parents=True)
                write_json(material_dir / "features.json", {"features": features, "climate_features": climate})
                numeric = table[features].apply(pd.to_numeric, errors="coerce")
                numeric.corr(method="spearman").to_csv(material_dir / "feature_correlations.csv")
            for alias, original_target in aliases.items():
                metadata = _target_metadata(original_target)
                target_kind = metadata["target_kind"]
                if progress is not None:
                    progress({"event": "target", "material": surface,
                              "target": original_target, "status": "started"})
                task_dir = material_dir / alias
                # Hand fitting and its checkpoint only the admitted X, this y, identity and weights.
                task_table = table[[*features, "row_id", "group_id", "delta_days", alias]]
                if features:
                    def model_progress(event):
                        if progress is not None:
                            progress({**event, "material": surface, "target": original_target})
                    def build_task(destination):
                        result = search_levels(task_table, features, alias, destination, partitions=plan,
                            climate_features=climate, seed=cfg.get("seed", 42), weight_column="delta_days",
                            model_options=options, progress=model_progress, target_kind=target_kind)
                        result.update(original_target=original_target, target_dataset=dataset, **metadata)
                        write_json(destination/"summary.json", result)
                        return result
                    key = task_key(task_table, plan, features, climate, alias, cfg.get("seed", 42), "delta_days", options,
                                   target_kind=target_kind, extra={"original_target": original_target, "target_dataset": dataset})
                    cache = Path(options["cache_dir"]) if options["cache_dir"] else pipeline_out/"09_model_tasks"
                    summary = verified_task(cache, key, build_task, task_dir, model_progress)
                else:
                    summary = _slot_without_features(task_table, alias, original_target)
                    summary["target_dataset"] = dataset
                    task_dir.mkdir()
                    write_json(task_dir / "summary.json", summary)
                if target_kind == "signed_pci_rate":
                    prediction_path = task_dir / "holdout_predictions.csv"
                    predictions = _read(prediction_path) if prediction_path.is_file() else None
                    interval_diagnostics.extend(rate_interval_diagnostics(table, plan, predictions, surface))
                summaries.append({"material": surface, **summary})
                if progress is not None:
                    progress({"event": "target", "material": surface,
                              "target": original_target, "status": "completed",
                              "result_status": summary["status"]})
        if interval_diagnostics:
            pd.DataFrame(interval_diagnostics).to_csv(staging / "rate_interval_diagnostics.csv", index=False)
        climate_stats = [_stage_stats(pipeline_report, "04_climate_" + s) for s in surfaces]
        partition_stats = _stage_stats(pipeline_report, "07_partitions")
        input_stats = _stage_stats(pipeline_report, "01_split")
        target_mode = "end_inspection_deduct_family_totals"
        if any(entry["target_dataset"] == "individual" for entry in target_map):
            target_mode += "_and_individual_codes"
        if "signed_pci_rate" in kinds:
            target_mode += "_and_pci_rate"
        audit = {"schema_version": 1, "task_mode": "original_pipeline",
                 "target_mode": target_mode, "metric_weighting": "interval_days",
                 "observations": {"accounting": {"input_rows": input_stats.get("input_rows"),
                                                   "accepted_rows": input_stats.get("retained_rows"),
                                                   "rejected_rows": input_stats.get("excluded_rows")}},
                 "features": sorted(all_features), "climate_features": sorted(all_climate),
                 "model_rows": next_row,
                 "climate": {"mode": "original_era5_interval_pg_aging", "rows": sum(int(v.get("rows", 0)) for v in climate_stats),
                             "rows_with_climate": sum(int(v.get("rows_with_climate", 0)) for v in climate_stats),
                             "download_start_year": cfg.get("climate_start_year"),
                             "download_end_year": cfg.get("climate_end_year"),
                             "historical_window_verified": None},
                 "partition": {"grouping": "declared_group", "validation_groups": len(plan),
                               "shared_plan": "07_modeling/partitions.csv", **partition_stats},
                 "analysis_note": "Original inspection-pair, interval climate, pavement-grade and construction-aging definitions are preserved. This is retrospective explanatory modeling, not a prospective forecast.",
                 "stages": safe_stages(pipeline_report), **full_audit_details(pipeline_report),
                 "source_report": "run_report.json"}
        write_json(staging / "sweep_summary.json", {"summaries": summaries, "audit": audit})
        staging.rename(out)
    except Exception:
        if staging.exists():
            failed = out.parent / ("09_local_models_failed_" + uuid.uuid4().hex[:12])
            staging.rename(failed)
        raise
    return summaries, audit, sorted(path for path in out.rglob("*") if path.is_file())


def _report_surfaces(models, summaries):
    """Read admitted stage-07 rows; recover coordinates by the saved curated-row key."""
    for material in sorted({row["material"] for row in summaries}):
        folder = models.parent / "07_modeling" / "partitioned"
        table_path = folder / f"{material}.csv"
        audit_path = folder / f"{material}_feature_audit.csv"
        if not _header(table_path) or not _header(audit_path):
            continue
        feature_audit = _read(audit_path)
        features = feature_audit.loc[feature_audit.disposition.eq("KEEP"), "column"].tolist()
        targets = [row.get("original_target") or row["target"] for row in summaries if row["material"] == material]
        wanted = {*features, *targets, "latitude", "longitude", "_pipeline_model_row"}
        table = pd.read_csv(table_path, usecols=lambda c: c in wanted, dtype=str, keep_default_na=False)
        individual_targets = [row["original_target"] for row in summaries
                              if row["material"] == material and row.get("target_dataset") == "individual"]
        if individual_targets:
            # Outcomes meet only in the descriptive report. Preserve the curated inspection-pair identity.
            code_path = folder / "individual" / f"{material}.csv"
            code_columns = ["_pipeline_model_row", *individual_targets]
            if not set(code_columns) <= set(_header(code_path)) or "_pipeline_model_row" not in table:
                raise SafeError("FULL_REPORT_INDIVIDUAL_TARGET_DATASET_MISSING")
            codes = pd.read_csv(code_path, usecols=code_columns, dtype=str, keep_default_na=False)
            if (table._pipeline_model_row.duplicated().any() or codes._pipeline_model_row.duplicated().any()
                    or set(codes._pipeline_model_row) != set(table._pipeline_model_row)):
                raise SafeError("FULL_REPORT_TARGET_DATASET_ROWS_MISMATCH")
            table = table.join(codes.set_index("_pipeline_model_row"), on="_pipeline_model_row", validate="one_to_one")
        coords = table.reindex(columns=["latitude", "longitude"])
        curated = models.parent / "06_curated" / f"{material}.csv"
        if ("_pipeline_model_row" in table and {"latitude", "longitude"} <= set(_header(curated))
                and not {"latitude", "longitude"} <= set(table)):
            source = pd.read_csv(curated, usecols=["latitude", "longitude"])
            positions = pd.to_numeric(table["_pipeline_model_row"], errors="coerce")
            coords = source.reindex(positions).set_axis(table.index)
        yield material, table, features, targets, coords


def consolidate_full_models(out: Path, summaries: list[dict] | None = None,
                            audit: dict | None = None, report_out: Path | None = None, *,
                            pipeline_report: dict | None = None, qualification_link: bool = False) -> list[Path]:
    """Build the report separately so its checkpoint does not rewrite model files."""
    out = Path(out)
    if summaries is None or audit is None:
        saved = read_json(out / "sweep_summary.json")
        summaries, audit = saved["summaries"], saved["audit"]
    audit = dict(audit)
    report_out = Path(report_out) if report_out is not None else out.parent / "10_report"
    if not disjoint(report_out.resolve(), out.resolve()):
        raise SafeError("FULL_REPORT_MUST_BE_SEPARATE_FROM_MODELS")
    Boundary.create(source_root(), report_out)
    if pipeline_report is None:
        saved_report = out.parent / "run_report.json"
        reject_links(saved_report)
        if saved_report.is_file():
            pipeline_report = read_json(saved_report)
    if pipeline_report is not None:
        audit["stages"] = safe_stages(pipeline_report)
        audit.update(full_audit_details(pipeline_report))
    write_json(report_out / "report_audit.json", audit)
    build_study_report(report_out, summaries, audit, model_root=out, surfaces=_report_surfaces(out, summaries))
    links = []
    for link_source in ("rate_benchmark.csv", "rate_interval_diagnostics.csv"):
        reject_links(out / link_source)
    if (out / "rate_benchmark.csv").is_file():
        benchmark = quote(Path(os.path.relpath(out / "rate_benchmark.csv", report_out)).as_posix())
        benchmark_links = [f'<a href="{benchmark}">Evaluation fingerprints by surface and partition</a>']
        if (out / "rate_interval_diagnostics.csv").is_file():
            intervals = quote(Path(os.path.relpath(out / "rate_interval_diagnostics.csv", report_out)).as_posix())
            benchmark_links.append(f'<a href="{intervals}">Errors and coverage by inspection interval</a>')
        links.append('<section><h2>Compare PCI deterioration runs</h2><p>' + ' · '.join(benchmark_links) + '</p></section>')
    if qualification_link:
        qualification = quote(Path(os.path.relpath(out.parent / "11_qualification/qualification.html", report_out)).as_posix())
        links.append(f'<section><h2>Run qualification</h2><p><a href="{qualification}">Open integrity, saved-model and deployment evidence</a>. Cached ERA5 and observed live downloads are reported separately.</p></section>')
    if links:
        dashboard = report_out / "dashboard.html"
        html = dashboard.read_text(encoding="utf-8").replace("<!-- run report links -->", "".join(links), 1)
        dashboard.write_text(html, encoding="utf-8")
    return [report_out / "report_audit.json", *[report_out / name for name in (
        "dashboard.html", "target_summary.csv", "feature_importance.csv", "model_leaderboard.csv", "predictions.csv",
        "two_stage_predictions.csv", "two_stage_metrics.csv", "candidate_comparisons.csv", "family_summary.csv",
        "candidate_predictions.csv", "family_importance.csv", "candidate_importance.csv", "model_runtime.csv")]]


def rebuild_full_report(workspace: Path) -> Path:
    """Read completed local stages and atomically publish a sibling report directory."""
    import contextlib
    import traceback
    from .autorun import external_path
    from .security import refuse_public_execution

    refuse_public_execution()
    public = source_root()
    run = external_path(workspace, public)
    boundary = Boundary(public, run)  # Opening the original run must not chmod or create it.
    marker = boundary.output("full_result.json")
    run_report = boundary.path("pipeline/run_report.json")
    sweep = boundary.path("pipeline/09_local_models/sweep_summary.json")
    if not all(path.is_file() for path in (marker, run_report, sweep)):
        raise SafeError("REPORT_REQUIRES_COMPLETED_FULL_RUN")
    pipeline = read_json(run_report)
    if (read_json(marker).get("status") != "completed"
            or pipeline.get("status") not in {"completed", "completed_with_warnings"}):
        raise SafeError("REPORT_REQUIRES_COMPLETED_FULL_RUN")
    qualification = boundary.path("pipeline/11_qualification/qualification.html")
    destination = run.parent / ("pavement-report-" + uuid.uuid4().hex)
    with tempfile.TemporaryDirectory(dir=run.parent, prefix=".pavement-report-") as temporary:
        staging = Path(temporary)
        log = staging / "runtime.log"
        try:
            with log.open("w", encoding="utf-8") as stream, contextlib.redirect_stderr(stream), contextlib.redirect_stdout(stream):
                consolidate_full_models(sweep.parent, report_out=staging, pipeline_report=pipeline,
                                        qualification_link=qualification.is_file())
        except SafeError:
            raise
        except Exception:
            with log.open("a", encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
            log.rename(destination.with_suffix(".log"))
            raise SafeError("REPORT_REBUILD_FAILED_CHECK_PRIVATE_REPORT_LOG_BESIDE_RUN") from None
        staging.rename(destination)
    return destination / "dashboard.html"
