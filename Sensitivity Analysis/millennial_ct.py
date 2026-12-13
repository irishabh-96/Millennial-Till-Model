"""CT -> NT transition runs with the compiled hourly Millennial-Till model (millennial_nt.step).

Same schedule and tillage intensity as Execute_All_Sites.py / Soil_Carbon_Model.long_run:
  year 1: no operations (TF = 0); CT years: tillage + residue incorporation at each year boundary (TF = 1),
  TF = 2 otherwise; NT years: harvest at each year boundary (TF = 3), TF = 4 otherwise.
  TI = (TI_sand + TI_AI) / 2, with TI_AI from the aridity index AI = PET / mean annual rainfall (Hill function)
  and TI_sand a logistic function of sand content (constants as in Execute_All_Sites.py).
Rainfall and NPP come from millennial_nt.prepare (seeded 50-year rainfall block, repeated), so runs are reproducible.
Delta SOC = SOC in NT year k minus mean SOC over the last ct_avg_years of CT. The reported dSOC is taken at each
site's NT experiment duration (settings["sites"][site]["nt_duration_years"]), as in the manuscript.
With the 709-yr MAOC turnover, the CT spin-up must be several thousand years (default 3000); the 600-yr
spin-up of Execute_All_Sites.py leaves MAOC far from equilibrium.
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from numba import njit

# Tillage-intensity constants from Execute_All_Sites.py
KA_FINAL, N_FINAL, R_MAX, S50, K_SAND = 9.0132, 1.7444, 3.8, 25.0, 0.08


def compute_TI(AI):
    norm = R_MAX ** N_FINAL / (KA_FINAL ** N_FINAL + R_MAX ** N_FINAL)
    return min((AI ** N_FINAL / (KA_FINAL ** N_FINAL + AI ** N_FINAL)) / norm, 1.0)


def TI_from_sand(sand):
    return 1.0 / (1.0 + np.exp(-K_SAND * (sand - S50)))


def make_runner(step):
    """Compile a CT -> NT runner around a model's hourly step(state, rain, npp, theta, fixed, TF0, TI)."""
    @njit
    def run(state, rain, npp, theta, fixed, TI, ct_years, nt_years):
        years = ct_years + nt_years
        annual = np.zeros((years, 8))
        ct_end = ct_years * 8760
        for i in range(years * 8760):
            if i <= ct_end:
                if i < 8760:
                    TF0 = 0
                elif i % 8760 == 0:
                    TF0 = 1
                else:
                    TF0 = 2
                ti = TI
            else:
                TF0 = 3 if i % 8760 == 0 else 4
                ti = 0.0
            state = step(state, rain[i % len(rain)], npp[i % 8760], theta, fixed, TF0, ti)
            for k in range(8):
                annual[i // 8760, k] += state[k] / 8760.0
        return annual
    return run


def make_output_runner(step_with_outputs, n_diagnostics):
    """Same CT/NT schedule, retaining annual means of the original outputs."""
    @njit
    def run(state, rain, npp, theta, fixed, TI, ct_years, nt_years):
        years = ct_years + nt_years
        annual = np.zeros((years, 8 + n_diagnostics))
        ct_end = ct_years * 8760
        for i in range(years * 8760):
            if i <= ct_end:
                if i < 8760:
                    TF0 = 0
                elif i % 8760 == 0:
                    TF0 = 1
                else:
                    TF0 = 2
                ti = TI
            else:
                TF0 = 3 if i % 8760 == 0 else 4
                ti = 0.0
            state, diagnostics = step_with_outputs(state, rain[i % len(rain)], npp[i % 8760], theta, fixed, TF0, ti)
            for k in range(8):
                annual[i // 8760, k] += state[k] / 8760.0
            for k in range(n_diagnostics):
                annual[i // 8760, 8 + k] += diagnostics[k] / 8760.0
        return annual
    return run


def site_TI(settings, site, rain):
    p = settings["sites"][site]
    rpy = rain.sum() / settings["weather_years"] * 1000.0        # mean annual rainfall, mm
    AI = p["PET"] / rpy
    return 0.5 * (TI_from_sand(p["sand"]) + compute_TI(AI)), AI


def run_all(model, settings, theta, ct_years=3000, nt_years=100, ct_avg_years=100, nt_report=(10, 20, 30, 50, 100), include_outputs=True):
    """Run every site; returns (annual pools by site, summary table with Delta SOC)."""
    data = model.prepare(settings)
    run = make_output_runner(model.step_with_outputs, len(model.DIAGNOSTIC_NAMES)) if include_outputs else make_runner(model.step)
    columns = model.POOL_NAMES + ["s", "NPP_c"] + (model.DIAGNOSTIC_NAMES if include_outputs else [])
    th = np.array([theta[k] for k in model.PARAMETERS], dtype=float)
    annual_by_site, rows = {}, []
    for site, (fixed, rain, npp, initial) in data.items():
        TI, AI = site_TI(settings, site, rain)
        ann = run(initial, rain, npp, th, fixed, TI, ct_years, nt_years)
        df = pd.DataFrame(ann, columns=columns)
        df["SOC"] = df[["A", "P", "M", "DOC", "B"]].sum(axis=1)
        df.index = np.arange(1, len(df) + 1); df.index.name = "Year"
        annual_by_site[site] = df
        ct = df.loc[ct_years - ct_avg_years + 1:ct_years]
        row = dict(Site=site, AI=AI, TI=TI, SOC_CT=ct.SOC.mean(), A_CT=ct.A.mean(), P_CT=ct.P.mean(), M_CT=ct.M.mean(),
                   B_CT=ct.B.mean(), B_CT_min=ct.B.min(), P_CT_trend_per_yr=np.polyfit(ct.index, ct.P, 1)[0])
        for k in nt_report:
            if k <= nt_years:
                row[f"dSOC_NT{k}"] = df.loc[ct_years + k, "SOC"] - row["SOC_CT"]
        # nt = df.loc[ct_years + nt_years]
        # Pools and Delta SOC at the end of the site's NT experiment (settings["sites"][site]["nt_duration_years"]),
        # as in the manuscript; falls back to the last simulated year if the duration is not given.
        dur = settings["sites"][site].get("nt_duration_years")
        if dur is not None and not 1 <= int(dur) <= nt_years:
            raise ValueError(f"{site}: nt_duration_years = {dur} is outside 1..nt_years ({nt_years}); raise nt_years.")
        k_end = int(dur) if dur is not None else nt_years
        nt = df.loc[ct_years + k_end]
        row.update(NT_years=k_end, SOC_NT=nt.SOC, dSOC=nt.SOC - row["SOC_CT"],
                   observed_dSOC=settings["sites"][site].get("observed_dsoc"),
                   A_NT=nt.A, P_NT=nt.P, M_NT=nt.M, B_NT=nt.B)
        rows.append(row)
    return annual_by_site, pd.DataFrame(rows)


def save_results(annual_by_site, summary, settings, theta, output="Results"):
    """Export legacy-compatible annual CSVs plus effective parameter settings."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    effective = json.loads(json.dumps(settings))
    for k in effective["original"]:
        if k in theta:
            effective["original"][k] = float(theta[k])
    # klm is consumed from settings, not the theta vector.
    (root / "settings-calibrated.json").write_text(json.dumps(effective, indent=2))
    summary.to_csv(root / "final_CT_NT_summary.csv", index=False)
    legacy = ["s", "phi", "ksstr", "P", "DOC", "A", "M", "B", "Fa", "Fpa", "Flb", "Fl", "Flm", "Fpl", "Fbm", "Fld", "Fal", "lk", "npp_", "L", "Fi", "Flpom", "decomp"]
    for site, df in annual_by_site.items():
        columns = [k for k in legacy if k in df] + [k for k in df if k not in legacy]
        df[columns].to_csv(root / f"{site}_Test_Zr.csv", index_label="Years")
    pd.Series({**effective["original"], **effective["shared"]}, name="Value").to_csv(root / "Common_Parameters.csv", index_label="Parameter")
    import millennial_nt as model
    inputs = []
    for site, p in effective["sites"].items():
        full = {**effective["shared"], **p}
        inputs.append(dict(Site=site, **p, alpha=p["rain_alpha"], lbd=p["rain_lbd"], Qmax=model.qmax(full), phitot=model.porosity(p["sand"], p["phitex"])))
    pd.DataFrame(inputs).to_csv(root / "Site_Inputs.csv", index=False)
    return root
