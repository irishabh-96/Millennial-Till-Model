"""Bounded least-squares objective for the coupled hourly NT model. No MCMC."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from tqdm.auto import tqdm
from century_nt import KEYS, STATE, POOLS, advance, poisson_rain

_DATA = None
_CONFIG = None


class EvaluationBudgetReached(Exception):
    pass


def initialize(data, config):
    global _DATA, _CONFIG
    _DATA, _CONFIG = data, config


def predict_site(task):
    """Every trial starts from that site's uploaded initial conditions."""
    site, theta = task
    p, rain, npp, x = _DATA[site]
    x = x.copy()
    cfg = _CONFIG
    previous = None
    previous_s = np.nan
    passes = 0
    relative = drift = np.inf
    history = []
    for year in range(cfg['window_years'], cfg['max_years'] + 1, cfg['window_years']):
        x, annual, valid = advance(x, rain, npp, theta, p,
                                  (year - cfg['window_years']) * 8760, cfg['window_years'])
        mean = annual.mean(axis=0)
        status = 'Running' if valid else 'Invalid_state'
        if valid and previous is not None:
            # Five soil pools plus surface residue must settle; SOC alone is insufficient.
            change = np.abs(mean[1:7] - previous[1:7])
            relative = float(np.max(change / np.maximum(np.abs(mean[1:7]), 1.0)))
            drift = float(np.max(change / cfg['window_years']))
            passed = (relative <= cfg['relative_tolerance']
                      and drift <= cfg['absolute_drift_gC_m2_year']
                      and abs(x[0] - previous_s) <= cfg['moisture_tolerance'])
            passes = passes + 1 if passed and year >= cfg['min_years'] else 0
            if passes >= cfg['consecutive_passes']:
                status = 'Settled'
        history.append(dict(Year=year, SOC=float(mean[3:6].sum()),
                            Max_Pool_Change_Fraction=relative,
                            Max_Pool_Drift_gC_m2_year=drift,
                            **{k: float(mean[i + 1]) for i, k in enumerate(POOLS)}))
        if status in ['Settled', 'Invalid_state']:
            break
        previous, previous_s = mean.copy(), float(x[0])
    if status == 'Running':
        status = 'Not_settled_by_limit'
    row = dict(Site=site, Observed_SOC=cfg['sites'][site]['observed_soc'],
               Simulated_SOC=float(mean[3:6].sum()) if valid else np.nan,
               Status=status, Years_Run=year,
               Max_Pool_Change_Fraction=relative,
               Max_Pool_Drift_gC_m2_year=drift,
               **{k: float(mean[i]) for i, k in enumerate(STATE)})
    row['RSD_surface'] = row['RSD']
    return row, history


def prepare(config):
    """Generate and reuse a fixed 50-year weather block, with seasonal NPP."""
    data = {}
    for index, (site, record) in enumerate(config['sites'].items()):
        d = record['inputs']
        d["kstot"] = d["kstex"]
        d["phitot"] = d["phitex"]

        if not 0 < d["phitex"] <= d["phitot"] < 1:
            raise ValueError(f"{site}: invalid porosity inputs.")
            
        p = np.array([{**config['shared'], **d}[k] for k in KEYS], dtype=float)
        rain = poisson_rain(config['weather_years'] * 8760, d['lambda_day'] / 24,
                            d['alpha_m'], config['seed'] + index)
        days = np.arange(365)
        shape = np.sin(np.pi * days / 365)
        npp = np.repeat(d['annual_avg_npp'] * (shape / np.sum(shape)), 24)
        initial = record['initial']
        x = np.array([initial[k] for k in ['s', 'StrLitter0', 'MetLitter0',
                     'ACTIVE0', 'SLOW0', 'PASSIVE0', 'RSD0', 'NPP_c', 'db0', 'dbp0']], dtype=float)
        data[site] = (p, rain, npp, x)
    return data


def metrics(table):
    observed = table['Observed_SOC'].to_numpy()
    error = table['Simulated_SOC'].to_numpy() - observed
    return dict(RMSE=float(np.sqrt(np.mean(error**2))),
                MAE=float(np.mean(np.abs(error))),
                R2=float(1 - np.sum(error**2) / np.sum((observed - observed.mean())**2)))


def calibrate(output='CENTURY_Calibration_LitterSOC_Run1', workers=6, max_evaluations=200, config_file=None, config=None, start_file=None):
    """Fit five shared rates globally. The evaluation limit is a budget, not convergence."""
    cfg_path = Path(config_file) if config_file else Path(__file__).with_name('settings.json')
    cfg = json.loads(json.dumps(config)) if config is not None else json.loads(cfg_path.read_text())
    if cfg['parameters'] != ['kls', 'klm', 'ka', 'ks', 'kp'] or cfg['soc_pools'] != ['ACTIVE', 'SLOW', 'PASSIVE']:
        raise ValueError(
            'This workflow fits kls/klm/ka/ks/kp and compares ACTIVE + SLOW + PASSIVE.'
        )
    for name in ['weather_years', 'window_years', 'min_years', 'max_years']:
        if not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError(f'{name} must be a positive integer.')
    if cfg['window_years'] % cfg['weather_years'] or cfg['max_years'] % cfg['window_years']:
        raise ValueError('window_years must contain complete weather blocks; max_years complete windows.')
    if not isinstance(workers, int) or workers < 1 or not isinstance(max_evaluations, int) or max_evaluations < 1:
        raise ValueError('workers and max_evaluations must be positive integers.')
    names = cfg['parameters']
    original = np.array([cfg['shared'][k] for k in names], dtype=float)
    bounds = np.array([cfg['bounds'][k] for k in names], dtype=float)
    if np.any(bounds <= 0) or np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(original < bounds[:, 0]) or np.any(original > bounds[:, 1]):
        raise ValueError('Positive bounds must contain the original parameter values.')
    root = Path(output)
    # Optional starting point from an earlier calibration.
    # Keep original values and bounds unchanged.
    starting = original.copy()

    if start_file is not None:
        previous = pd.read_csv(start_file)

        if previous["Parameter"].duplicated().any():
            raise ValueError("Duplicate parameters in start_file.")

        starting = (
            previous.set_index("Parameter")
            .loc[names, "Calibrated"]
            .to_numpy(dtype=float)
        )

        if (
            not np.isfinite(starting).all()
            or np.any(starting < bounds[:, 0])
            or np.any(starting > bounds[:, 1])
        ):
            raise ValueError(
                "Starting parameters must be finite and within existing bounds."
            )
    root.mkdir(parents=True, exist_ok=False)
        
    (root / 'source_hashes.json').write_text(json.dumps({
        n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
        for n in ['century_nt.py', 'calibrate_century.py']}, indent=2))
    print('Preparing fixed site-specific rainfall and seasonal NPP; compiling hourly code...', flush=True)
    data = prepare(cfg)
    
    (root / 'settings.json').write_text(json.dumps(cfg, indent=2))
    
    np.savez_compressed(root / 'forcing.npz', **{f'{s}_{name}': arr for s, vals in data.items()
                        for name, arr in zip(['fixed', 'rain', 'npp', 'initial'], vals)})
    theta0 = original.copy()
    first = next(iter(data.values()))
    advance(first[3].copy(), first[1], first[2], theta0, first[0], 0, 1)
    pool = ProcessPoolExecutor(max_workers=min(workers, len(data)), initializer=initialize, initargs=(data, cfg)) if workers > 1 else None
    if pool is None:
        initialize(data, cfg)
    observations = np.array([r['observed_soc'] for r in cfg['sites'].values()])
    best = dict(cost=np.inf, theta=None, rows=None, histories=None)
    calls = 0
    cache = {}
    progress = tqdm(total=max_evaluations, desc='Model evaluation budget', unit='eval')
    lo, hi = np.log(bounds[:, 0]), np.log(bounds[:, 1])
    x0 = (np.log(starting) - lo) / (hi - lo)

    def evaluate(theta):
        nonlocal calls
        key = tuple(theta)
        if key in cache:
            return cache[key]
        if calls >= max_evaluations:
            raise EvaluationBudgetReached
        tasks = [(s, theta) for s in data]
        results = list(pool.map(predict_site, tasks)) if pool else [predict_site(t) for t in tasks]
        rows, histories = zip(*results)
        calls += 1
        table = pd.DataFrame(rows)
        eligible = bool((table['Status'] == 'Settled').all())
        cost = float(np.sum((table['Simulated_SOC'].to_numpy() - observations)**2)) if eligible else np.inf
        # Persist every attempted parameter vector and all site diagnostics.
        table.assign(Evaluation=calls).to_csv(root / 'site_diagnostics.csv', mode='a',
                                              header=calls == 1, index=False)
        with (root / 'evaluation_history.csv').open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['Evaluation', *names, 'All_Settled', 'RMSE'])
            if calls == 1:
                writer.writeheader()
            writer.writerow(dict(Evaluation=calls, **dict(zip(names, theta)), All_Settled=eligible,
                                 RMSE=float(np.sqrt(cost / len(data))) if eligible else ''))
        if eligible and cost < best['cost']:
            best.update(cost=cost, theta=theta.copy(), rows=table.copy(), histories=histories)
            table.to_csv(root / 'Best_SOC.csv', index=False)
            pd.DataFrame(dict(Parameter=names, Calibrated=theta)).to_csv(root / 'Best_parameters.csv', index=False)
        progress.update(1)
        if np.isfinite(best['cost']):
            progress.set_postfix(best_RMSE=f"{np.sqrt(best['cost'] / len(data)):.2f}")
        if not eligible:
            raise RuntimeError('A trial did not settle or produced an invalid state. '
                               'Stopped without assigning an artificial SOC penalty. '
                               f'Inspect {root / "site_diagnostics.csv"}; best completed fit is retained.')
        cache[key] = (cost, table)
        return cache[key]

    try:
        _, baseline = evaluate(theta0)
        baseline.to_csv(root / 'Original_SOC.csv', index=False)
        initial_cost = best['cost']
        simplex = np.tile(x0, (len(names) + 1, 1))
        for i in range(len(names)):
            simplex[i + 1, i] = min(x0[i] + 0.08, 1.0)

        def objective(z):
            # Rates are searched in log space; objective remains unweighted SOC SSE.
            theta = starting.copy() if np.array_equal(z, x0) else np.exp(lo + np.asarray(z) * (hi - lo))
            return evaluate(theta)[0]

        try:
            result = minimize(objective, x0, method='Nelder-Mead', bounds=[(0, 1)] * len(names),
                              options=dict(maxfev=max_evaluations + 1, initial_simplex=simplex, xatol=1e-3, fatol=1.0))
        except EvaluationBudgetReached:
            result = SimpleNamespace(success=False, message='Evaluation budget reached; best settled result retained.')
        status = str(result.message)
        parameter_table = pd.DataFrame({
            "Parameter": names,
            "Original": original,
            "Starting": starting,
            "Calibrated": best["theta"],
            "Lower_Bound": bounds[:, 0],
            "Upper_Bound": bounds[:, 1],
        })
        soc = best['rows'].copy()
        soc.insert(2, 'Original_SOC', baseline['Simulated_SOC'].to_numpy())
        soc['Residual'] = soc['Simulated_SOC'] - soc['Observed_SOC']
        parameter_table.to_csv(root / 'Calibrated_parameters.csv', index=False)
        soc.to_csv(root / 'Calibrated_SOC.csv', index=False)
        for site, history in zip(data, best['histories']):
            pd.DataFrame(history).to_csv(root / f'{site}_Settling.csv', index=False)
        report = dict(original=metrics(baseline), calibrated=metrics(soc),
                      evaluations=calls, optimizer_success=bool(result.success), message=status,
                      initial_SSE=initial_cost, final_SSE=best['cost'],
                      note='One bounded local search; budget completion is not proof of an optimum or unique parameters.')
        (root / 'fit_metrics.json').write_text(json.dumps(report, indent=2))
        return SimpleNamespace(parameters=parameter_table, soc=soc, metrics=report, output=root)
    finally:
        progress.close()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def plot_comparison(fit):
    """One observed/original/calibrated comparison figure, displayed and saved."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 13})
    d = fit.soc
    x = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for offset, name, color in [(-0.25, 'Observed_SOC', 'gray'), (0, 'Original_SOC', 'steelblue'),
                                (0.25, 'Simulated_SOC', 'coral')]:
        axes[0].bar(x + offset, d[name], width=0.25, color=color, label=name.replace('_SOC', '').replace('Simulated', 'Calibrated'))
    axes[0].set_xticks(x, d['Site'])
    axes[0].set_ylabel('SOC (g C m$^{-2}$)')
    axes[0].legend(frameon=False)
    for name, color, label in [('Original_SOC', 'steelblue', 'Original'), ('Simulated_SOC', 'coral', 'Calibrated')]:
        axes[1].scatter(d['Observed_SOC'], d[name], color=color, label=label)
    limits = [0, max(d[['Observed_SOC', 'Original_SOC', 'Simulated_SOC']].max()) * 1.1]
    axes[1].plot(limits, limits, 'k--', lw=1)
    for _, row in d.iterrows():
        axes[1].annotate(row['Site'], (row['Observed_SOC'], row['Simulated_SOC']), xytext=(4, 4), textcoords='offset points', fontsize=9)
    axes[1].set(xlim=limits, ylim=limits, xlabel='Observed SOC (g C m$^{-2}$)', ylabel='Simulated SOC (g C m$^{-2}$)')
    axes[1].legend(frameon=False)
    fig.savefig(fit.output / 'SOC_Comparison.png', dpi=300, bbox_inches='tight')
    fig.savefig(fit.output / 'SOC_Comparison.pdf', bbox_inches='tight')
    plt.show()
    return fig
