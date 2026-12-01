"""Aggregate recorded model diagnostics without displaying private exception text."""
from collections import Counter, defaultdict
from math import isfinite


_TASK_WARNINGS = {
    "no_valid_target": "No finite target values remained for this task.",
    "insufficient_groups": "The holdout is empty or fewer than two development groups have usable observations.",
    "insufficient_fold_coverage": "Usable targets do not cover the planned development folds.",
    "no_features": "The feature audit retained no predictors for this task.",
}

# The candidate-comparison stage propagates earlier model failures into its totals.
# The larger saved count includes those failures once when only summaries remain.
def _count(value):
    try:
        value = float(value)
        return int(value) if isfinite(value) and value > 0 and value.is_integer() else 0
    except (ValueError, TypeError, OverflowError):
        return 0


def model_findings(summaries, model_rows):
    """Return severity, surface/target, finding, count, unit and a fixed explanation."""
    by_task = defaultdict(list)
    for row in model_rows:
        by_task[(row["material"], row["target"])].append(row)
    findings = []
    for summary in summaries:
        target = summary.get("original_target")
        if not isinstance(target, str) or not target:
            target = summary["target"]
        scope = f'{summary["material"]} · {target}'
        status = summary.get("status")
        if status in _TASK_WARNINGS:
            findings.append(("Warning", scope, "Model task skipped", 1, "task", _TASK_WARNINGS[status]))

        counts = Counter()
        impact_failures = set()
        for row in by_task[(summary["material"], target)]:
            status = row.get("comparison_status")
            if not isinstance(status, str) or not status:
                status = row.get("candidate_status")
            if isinstance(status, str):
                if status.startswith("timed_out"):
                    counts["Model attempt timed out"] += 1
                elif status.startswith("failed"):
                    counts["Model attempt failed"] += 1
                elif status in {"unavailable", "unsupported"}:
                    counts["Model unavailable or unsupported"] += 1
            impact_status = row.get("importance_status")
            if impact_status in {"timed_out", "failed"}:
                counts["Feature impact " + impact_status.replace("_", " ")] += 1
                impact_failures.add((row["candidate"], row["feature_set"]))
        primary_impact = summary.get("importance_status")
        if primary_impact in {"timed_out", "failed"} and (summary.get("candidate"), "all") not in impact_failures:
            counts["Feature impact " + primary_impact.replace("_", " ")] += 1

        reported = max(_count(summary.get("candidate_failure_count")), _count(summary.get("comparison_failure_count")))
        detailed = counts["Model attempt failed"] + counts["Model attempt timed out"]
        if reported > detailed:
            counts["Model failure or timeout"] = reported - detailed
        unavailable = "Model unavailable or unsupported"
        counts[unavailable] = max(counts[unavailable], _count(summary.get("candidate_unavailable_count")))
        for issue, count in sorted(counts.items()):
            if not count:
                continue
            if issue.startswith("Feature impact "):
                findings.append(("Error", scope, issue, count, "model / predictor sets",
                                 "See the task summary and candidate comparison table for explanation status."))
            else:
                findings.append(("Warning" if issue == unavailable else "Error", scope, issue, count, "attempts",
                                 "See the model comparison and leaderboard tables for candidate status."))
    return findings
