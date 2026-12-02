"""Group saved dashboard findings by their recorded scope, severity and subject."""
from collections import defaultdict
from html import escape
import re

from .report_audits import audit_findings
from .report_model_diagnostics import model_findings


_STAGE = re.compile(r"(02_pairs|03_location_rate|04_climate|05_targets|06_pci|07_modeling)_(PCC|APC|AC_AAC_ACC)")
_STAGE_GROUP = {
    '02_pairs': 'Inspection pairing',
    '03_location_rate': 'Location and coordinates',
    '04_climate': 'Climate coverage',
    '05_targets': 'Deducts and PCI',
    '06_pci': 'Deducts and PCI',
    '07_modeling': 'Model preparation',
}


def _render(groups, notes):
    if not groups:
        return '<p>No errors or warnings were found in the available checks.</p>' + ''.join(notes)
    chunks = ['<p>Each group counts findings. A row can contribute to several findings. '
              'A dash means the run did not record a count.</p>', *notes]
    for severity in ('Error', 'Warning'):
        categories = groups.get(severity, {})
        if not categories:
            continue
        total = sum(map(len, categories.values()))
        chunks.append(f'<details><summary>{severity}s · {total:,} finding{"s" if total != 1 else ""}</summary>')
        for group, rows in sorted(categories.items()):
            chunks.append(f'<details><summary>{escape(group)} ({len(rows):,})</summary>'
                          '<div class="table-wrap"><table><thead><tr><th>Scope</th><th>Finding</th>'
                          '<th>Count</th><th>Unit</th><th>Details</th></tr></thead><tbody>')
            for _, scope, issue, count, unit, detail in sorted(rows, key=lambda row: (row[2], row[1])):
                cells = (scope, issue, f'{count:,}' if count is not None else '—', unit, detail)
                chunks.append('<tr>' + ''.join(f'<td>{escape(str(cell))}</td>' for cell in cells) + '</tr>')
            chunks.append('</tbody></table></div></details>')
        chunks.append('</details>')
    return ''.join(chunks)


def diagnostics_panels(audit, summaries, model_rows, findings_by_surface):
    """Return material panels and one run-wide panel (empty-string key).

    A pipeline-wide count has no material breakdown. Assign material only when
    the data check, task, or original pipeline stage recorded one explicitly.
    """
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    materials = set(findings_by_surface)
    labels = {}
    for row in summaries:
        material = row['material']
        materials.add(material)
        label = row.get('display_target')
        if isinstance(label, str) and label:
            for name in (row.get('target'), row.get('original_target')):
                if isinstance(name, str):
                    labels[(material, name)] = label

    def add(material, group, finding):
        severity, scope, issue, count, unit, detail = finding
        prefix = f'{material} · '
        if material and scope.startswith(prefix):
            name = scope[len(prefix):]
            scope = prefix + labels.get((material, name), name)
        groups[material][severity][group].append((severity, scope, issue, count, unit, detail))
        if material:
            materials.add(material)

    for finding in audit_findings(audit):
        _, scope, _, _, _, detail = finding
        material = ''
        if detail == 'See covariate_audit.csv.':
            group = 'Predictor values'
        elif detail == 'See observation_audit.json.' and ' · ' in scope:
            material = scope.split(' · ', 1)[0]
            group = 'Deducts and PCI'
        elif (stage := _STAGE.fullmatch(scope)):
            group = _STAGE_GROUP[stage[1]]
            material = stage[2]
        elif scope in ('Inspection intake', '01_split'):
            group = 'Inspection intake'
        elif scope == 'Climate':
            group = 'Climate coverage'
        else:
            group = 'Pipeline stages'
        add(material, group, finding)
    for finding in model_findings(summaries, model_rows):
        add(finding[1].split(' · ', 1)[0], 'Model fitting and evaluation', finding)
    for material, findings in findings_by_surface.items():
        for finding in findings:
            issue = finding[2]
            if issue in ('Missing coordinates', 'Invalid coordinates'):
                group = 'Location and coordinates'
            elif issue.startswith('Missing '):
                group = 'Missing values'
            elif issue.startswith('Constant '):
                group = 'Constant fields'
            else:
                group = 'Unexpected values'
            add(material, group, finding)

    notes = defaultdict(list)
    for material in materials - findings_by_surface.keys():
        notes[material].append('<p class="caption">Row-level checks unavailable for this material.</p>')
    if not materials:
        notes[''].append('<p class="caption">Row-level checks unavailable.</p>')
    if audit.get('task_mode') == 'original_pipeline' and 'pipeline_warnings' not in audit:
        notes[''].append('<p class="caption">Original pipeline warning log unavailable.</p>')
    return {name: _render(groups[name], notes[name]) for name in ['', *sorted(materials)]}
