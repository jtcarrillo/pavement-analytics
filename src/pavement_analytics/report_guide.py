"""Reading guides for the local pavement model report."""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd


SIGNED_PREDICTOR_GUIDE = (
    '<p>Each entry asks how much the selected model relies on one predictor to estimate '
    'annual PCI change. Its values are shuffled across holdout rows while the fitted model '
    'and other inputs stay fixed. The percentage is the average increase in weighted RMSE '
    'over five shuffles divided by the training-derived constant baseline’s holdout RMSE. '
    'For a baseline RMSE of 2.0 PCI points/year, a 10% impact means the shuffled predictions '
    'miss by an extra 0.20 PCI points/year in RMSE. A negative impact means shuffling reduced error. '
    'The sign of the impact gives no direction of physical effect. Related climate variables can '
    'substitute for one another. Shuffling the climate block together measures their joint influence.</p>'
)


def _table(headers, rows):
    head = ''.join(f'<th scope="col">{escape(value)}</th>' for value in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in row)
                   + '</tr>' for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _number(value, spec='.3f'):
    try:
        return format(float(value), spec) if np.isfinite(float(value)) else '—'
    except (ValueError, TypeError):
        return '—'


def score_guide(summary_rows, predictions=None):
    """Interpret score scale and show this material's selected rate model on its own holdout."""
    parts = [
        '<p><strong>R² measures improvement in squared error relative to the spread of observed '
        'holdout outcomes.</strong> R² = 1 − Σw(y − ŷ)² / Σw(y − ȳ)², where ȳ is the weighted '
        'holdout mean. A constant holdout outcome gives an undefined R². The reference mean here uses '
        'the evaluation outcomes. For a deployable comparison, use the training-derived baseline scored on those same rows.</p>',
        _table(['Weighted holdout R²', 'How to read it'], [
            ['Below 0', 'Larger squared error than always predicting the holdout mean.'],
            ['0', 'Matches the squared error of the holdout mean.'],
            ['0.10', '10% less squared error, about 5% lower RMSE than the holdout-mean reference.'],
            ['0.50', '50% less squared error, about 29% lower RMSE.'],
            ['0.90', '90% less squared error, about 68% lower RMSE.'],
            ['1.00', 'Every prediction matches the observed outcome.'],
        ]),
        '<p>MAE is the weighted mean absolute miss. RMSE squares each miss before averaging and '
        'taking the square root, so a few large misses can raise it. Both use the target’s units. '
        'A “great” score depends on how much error your decision can tolerate at new sites. A model '
        'can match the average decline yet miss individual sections. Compare its MAE and RMSE with a '
        'baseline on the same rows and check the share within a meaningful tolerance.</p>'
    ]
    records = (summary_rows.to_dict('records') if isinstance(summary_rows, pd.DataFrame) else summary_rows)
    for row in records:
        if row.get('target_kind') != 'signed_pci_rate' and row.get('target') != 'DetRatePerYear':
            continue
        parts.append('<h3>Annual PCI change on held-out sites</h3>')
        if _number(row.get('holdout_rmse')) == '—':
            parts.append('<p>No holdout RMSE was recorded for this rate model.</p>')
            continue
        parts.append(_table(['Selected model', 'MAE', 'RMSE', 'Training-mean baseline RMSE',
                             'RMSE reduction vs baseline', 'R²'], [[
            row.get('candidate') or '—', _number(row.get('holdout_mae')), _number(row.get('holdout_rmse')),
            _number(row.get('baseline_rmse')), _number(row.get('rmse_skill'), '.1%'), _number(row.get('holdout_r2')),
        ]]))
        parts.append('<p>Errors are in PCI points/year. The average annual change describes the level of '
                     'deterioration. The spread of the observed rates and the baseline error provide '
                     'the reference for judging how well this model distinguishes faster from slower decline.</p>')
        if predictions is None or predictions.empty or not {'target', 'actual', 'prediction', 'weight'} <= set(predictions):
            continue
        scored = predictions.loc[predictions.target == row['target']]
        if 'material' in scored and 'material' in row:
            scored = scored.loc[scored.material == row['material']]
        values = scored[['actual', 'prediction', 'weight']].apply(pd.to_numeric, errors='coerce')
        if values.empty or not np.isfinite(values).all().all() or (values.weight <= 0).any():
            continue
        actual, prediction, weights = values.to_numpy().T
        mean = np.average(actual, weights=weights)
        spread = np.sqrt(np.average((actual - mean) ** 2, weights=weights))
        error = np.abs(actual - prediction)
        parts.append(_table(['Weighted mean observed rate', 'Weighted SD of observed rate', 'Within ±1 PCI point/year',
                             'Within ±2 PCI points/year'], [[_number(mean), _number(spread),
            _number(np.average(error <= 1, weights=weights), '.1%'),
            _number(np.average(error <= 2, weights=weights), '.1%')]]))
        parts.append('<small>Shares use the saved holdout weights. The two tolerances are examples '
                     'for interpreting misses on individual inspection pairs.</small>')
    return ''.join(parts)


def feature_guide(audit, features, climate_features):
    """Describe dataset admission separately from training-fold model fitting."""
    original = audit.get('task_mode') == 'original_pipeline'
    if original:
        process = ('Preparation excludes endpoint outcomes, dates, group identifiers, the interval '
                   'weight and its duplicates, constant or all-missing fields, and near-unique text. '
                   'The private profile can retain coordinates or start-inspection distress fields and '
                   'drop additional columns. The per-material feature audit under '
                   '<code>pipeline/07_modeling/partitioned/</code> records each decision.')
    else:
        process = ('Preparation admits reviewed inspection covariates, honors any requested subset, '
                   'and excludes all-missing review fields. The climate stage supplies its own columns. '
                   'See <code>covariate_audit.csv</code> for inspection-field decisions.')
    lead = ''
    if features is not None:
        names = set(features)
        lead = (f'<strong>{len(names)} admitted predictors for this material, '
                f'including {len(names.intersection(climate_features))} climate predictors.</strong> ')
    guide = (f'<p>{lead}{process}</p><p>The full predictor set enters the model search. The comparison '
             'without climate uses the remaining predictors. The displayed permutation ranking is calculated '
             'after fitting. There is no automatic top-k selection by that ranking. Elastic Net can shrink '
             'coefficients to zero, and tree models select variables at individual splits. '
             'Imputation and encoding are fitted on each training fold.</p>')
    if original:
        guide += ('<h3>Inspection duration and weighting</h3>'
                  '<p><code>delta_days</code> is the number of days from the starting inspection to the ending '
                  'inspection. For <code>DetRatePerYear</code>, the calculation is '
                  '365 × (ending PCI − starting PCI) / <code>delta_days</code>. Ending deduct targets keep '
                  'their original units of deduct points.</p>'
                  '<p>The full pipeline uses <code>delta_days</code> as the sample weight for rate and deduct '
                  'model fitting, cross-validation scores and holdout MAE, RMSE and R². A 730-day pair carries '
                  'twice the weight of a 365-day pair within the same scoring set. The top-five table also '
                  'weights the holdout target mean and median by duration. Histogram counts, association '
                  'counts and the median observed rate within each duration band give each row equal weight.</p>'
                  '<p>The predictor list excludes <code>delta_days</code> and the weather coverage field '
                  '<code>IntervalYears</code>. Cumulative climate features can still reflect the length of the '
                  'interval. Models using observed interval weather describe the period between inspections. '
                  'A forecast made at the starting inspection would need a defined prediction horizon and '
                  'weather inputs available at that time.</p>')
    return guide


# Keys are generated column labels (before the full pipeline’s date-window suffix).
# Every equation below describes the transformation implemented in original/era5.py.
_INTERVAL = {
    'MeanTempF': ('Mean hourly air temperature (°F)', 'mean(A°F)'),
    'DailyMinAvgF': ('Mean daily low (°F)', 'mean over days of min(A°F)'),
    'DailyMaxAvgF': ('Mean daily high (°F)', 'mean over days of max(A°F)'),
    'DailyRangeAvgF': ('Mean daily air temperature swing (°F difference)', 'mean over days of max(A°F) − min(A°F)'),
    'AbsMinF': ('Coldest air temperature (°F)', 'min(A°F)'),
    'AbsMaxF': ('Hottest air temperature (°F)', 'max(A°F)'),
    'PavMinF': ('Lowest estimated pavement temperature (°F)', 'min over days of F(Pd), where Pd = 0.859 × daily min(A°C) + 1.7'),
    'CoolEvents6h': ('Distinct rapid skin-cooling events', 'Count local peaks of S(t) − S(t+6 h) above threshold θ (°C), separated by at least τ hours. Defaults θ = 10, τ = 24.'),
    'RainflowDamage': ('Cycle-range exposure index', 'Σ c × r^β over rainflow cycles, where r is peak-to-trough range in °C and c is 1 or ½. Default β = 3.5.'),
    'MaxCoolingExcursionF': ('Largest skin-temperature drop across any later time (°F difference)', 'max(0, max over i < j of S°F(i) − S°F(j))'),
    'ThermalAgingPhi': ('Cumulative temperature-driven aging index', 'Φ = Σ exp(−Ea/(R × Sₖ)) over available hourly skin temperatures from July 1 of the construction year to interval end. R = 8.314 J/(mol·K), default Ea = 75,000 J/mol.'),
    'ThermalAgingTeffF': ('Equivalent constant temperature for aging (°F)', 'F(−Ea / [R × ln(Φ/N)] − 273.15), where N is the count of valid skin-temperature hours in the integral.'),
    'ThermalAgingMissingYears': ('Gap preceding the available weather record (years)', 'max(0, first weather timestamp − July 1 of construction year), expressed in 365.25-day years.'),
    'LTPPAirLowC': ('Long-Term Pavement Performance cold air input (°C)', 'Mean across years of the coldest daily air minimum in each year.'),
    'LTPPAirHighC': ('Long-Term Pavement Performance hot air input (°C)', 'Mean across years of each year’s highest rolling 7-day mean of daily maximum air temperatures.'),
    'PavDesignLowC': ('Estimated cold pavement design temperature (°C)', '−1.56 + 0.72 × LTPPAirLowC − 0.004 × latitude² + 6.26 × log₁₀(Hlow+25) − 2.1z.'),
    'PavDesignHighC': ('Estimated hot pavement design temperature (°C)', '54.32 + 0.78 × LTPPAirHighC − 0.0025 × latitude² − 15.14 × log₁₀(Hhigh+25) + 3z.'),
    'PavPGGrade': ('Performance-grade temperature bins (°C)', 'Round the high design temperature up in 6°C steps starting at 46°C, and the low down from −10°C in 6°C steps. Combine the limits, e.g. PG 64-22.'),
    'PGLowNormalF': ('Cold normal (°F)', 'F(2nd percentile of daily Pd in the trailing window ending at the interval midpoint). Default window 20 years, minimum available span 10 years.'),
    'PGLowIntervalF': ('Coldest estimated daily pavement minimum within the interval (°F)', 'F(min Pd in the interval), where Pd = 0.859 × daily min(A°C) + 1.7.'),
    'DeltaPGLowF': ('Cold exposure relative to the local normal (°F difference)', 'PGLowIntervalF − PGLowNormalF. Negative means colder than the normal.'),
    'PGWindowYears': ('Available span for estimating the cold normal (years)', '(Last − first available daily date in the normal window) / 365.25 days.'),
    'IntervalStart': ('Weather coverage start (metadata)', 'Earliest hourly timestamp in the available interval.'),
    'IntervalEnd': ('Weather coverage end (metadata)', 'Latest hourly timestamp in the available interval.'),
    'IntervalYears': ('Available climate interval in years (metadata)', 'Y = (last − first available weather timestamp) / 365.25 days.'),
    'DataSource': ('Weather source (metadata)', 'Name of the gridded reanalysis used by the location lookup.'),
    'SnapDistanceCells': ('Weather grid displacement (metadata)', 'Search radius of the selected cell in grid steps.'),
    'SnapDistanceKm': ('Approximate displacement to selected cell (km, metadata)', 'Local grid approximation using 111.32 km per degree latitude and longitude scaled by cos(latitude).'),
}
for _hours in (3, 6, 12):
    _INTERVAL[f'Cooling{_hours}hF'] = (
        f'Largest skin-temperature drop over {_hours} hours (°F difference)',
        f'max over paired hourly observations of S°F(t) − S°F(t+{_hours} h).')
for _threshold in (10, 20):
    _INTERVAL[f'RainflowCycles{_threshold}C'] = (
        f'Thermal cycles with at least {_threshold}°C of swing',
        f'Σ c for rainflow cycles of S°C whose peak-to-trough range is ≥ {_threshold}°C. Full cycles count 1, half cycles count ½.')
for _column in ('CoolEvents6h', 'RainflowCycles10C', 'RainflowCycles20C', 'RainflowDamage'):
    _INTERVAL[_column + 'PerYear'] = ('Annualized ' + _INTERVAL[_column][0].lower(),
                                      f'{_column} / available climate interval in 365.25-day years.')


_WINDOW = {
    'era5_freezing_hours': ('Hours below freezing', 'Count hours with A < 0°C.'),
    'era5_freeze_thaw_days': ('Days crossing freezing', 'Count UTC days with min(A) < 0°C and max(A) > 0°C.'),
    'era5_hot_hours_30c': ('Hot hours', 'Count hours with A > 30°C.'),
    'era5_skin_degree_hours_above_40c': ('Skin-temperature exposure above 40°C', 'Σ max(0, S − 40°C) × 1 h.'),
    'era5_precipitation_total_mm': ('Total precipitation (mm)', 'Σ hourly precipitation in metres × 1,000.'),
    'era5_precipitation_max_daily_mm': ('Wettest day (mm)', 'max over UTC days of daily precipitation total in mm.'),
    'era5_wet_days_1mm': ('Wet days', 'Count UTC days with daily precipitation ≥ 1 mm.'),
    'era5_air_daily_min_mean_c': ('Mean daily air minimum (°C)', 'mean over days of min(A)'),
    'era5_air_daily_max_mean_c': ('Mean daily air maximum (°C)', 'mean over days of max(A)'),
    'era5_skin_cooling_events_6h_10c': ('Rapid skin-cooling events', 'Count local peaks of S(t−6 h) − S(t) > 10°C separated by at least 24 h.'),
    'era5_skin_max_cooling_excursion_c': ('Largest skin cooling (°C difference)', 'max(0, max over i < j of S(i) − S(j)).'),
    'era5_skin_rainflow_range_squared_c2': ('Squared range exposure (°C²)', 'Σ c × r² over rainflow cycles of skin temperature.'),
}
for _hours in (3, 6, 12):
    _WINDOW[f'era5_skin_cooling_max_{_hours}h_c'] = (
        f'Maximum {_hours}-hour skin cooling (°C difference)', f'max(0, max(S(t−{_hours} h) − S(t))).')
for _threshold in (10, 20):
    _WINDOW[f'era5_skin_rainflow_cycles_{_threshold}c'] = _INTERVAL[f'RainflowCycles{_threshold}C']
for _role, _symbol in [('air', 'A'), ('skin', 'S')]:
    for _stat in ('min', 'mean', 'max'):
        _WINDOW[f'era5_{_role}_{_stat}_c'] = (
            f'Hourly {_role} temperature, {_stat} (°C)', f'{_stat}({_symbol})')
    _WINDOW[f'era5_{_role}_daily_range_mean_c'] = (
        f'Mean daily {_role} temperature swing (°C difference)', f'mean over days of max({_symbol}) − min({_symbol})')


def climate_guide(climate_features, *, original=True, existing=False):
    """Only explain calculations for the active climate contract and recorded feature names."""
    names = sorted(set(climate_features))
    if not names:
        return '<p>No admitted climate predictors are recorded for this material.</p>'
    if existing:
        intro = ('These columns were supplied with the inspection data. Their calculation and '
                 'exposure window come from the source provider.')
    elif original:
        intro = ('A is 2-metre air temperature and S is surface skin temperature. The worker uses hourly '
                 'reanalysis within each inspection interval, with daily summaries in local solar time '
                 '(UTC + longitude/15 hours). F(x) = 1.8x + 32 converts °C to °F. A Fahrenheit '
                 'temperature difference uses the factor 1.8 alone. Observed interval weather is '
                 'retrospective. Settings described as defaults can be overridden in the run profile.')
    else:
        intro = ('A and S are hourly air and skin temperatures in °C. Calculations use the configured '
                 'lookback window ending immediately before the UTC inspection date. A complete hourly '
                 'record is required for the lookback features.')
    parts = [f'<p>{intro}</p>']
    if original and not existing:
        parts.append('<p>For the LTPP equations, latitude is in degrees, Hlow and Hhigh are pavement '
                     'depths in millimetres (defaults 20 and 0), and z is 0 at 50% reliability or 2 '
                     'at 98%. The default minimum available interval is three years. In the cold-normal '
                     'equation, Pd is the estimated local-day pavement minimum in °C.</p>')
    rows = []
    for name in names:
        key = str(name).split('_', 1)[0] if original else str(name)
        definition = None if existing else (_INTERVAL if original else _WINDOW).get(key)
        description, formula = definition or ('Supplied climate column', 'No calculation recorded for this column.')
        rows.append((name, description, formula))
    parts.append(_table(['Climate column', 'Quantity', 'Calculation'], rows))
    return ''.join(parts)
