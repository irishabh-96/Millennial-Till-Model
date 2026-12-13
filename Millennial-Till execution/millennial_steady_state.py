"""Time-averaged analytical steady state of the NT Millennial-Till model, and the NT calibration.

This is the solver used for the Dec 2026 revision. It replaces running the hourly model to
steady state inside the optimizer: each site's hourly soil-moisture series is computed once
(same water balance and rainfall as millennial_nt.py), the moisture- and temperature-dependent
factors are averaged over it, and the five carbon pools then follow from algebraic balances:

  MBC  (B):   CUE * Flb = Fbm  ->  <g(DOC, s)> = kmm / (CUE * vlm),  g = DOC*c/(DOC*c+KDOC) * O/(O+KO)
              so DOC is set by the microbial equilibrium alone (independent of NPP), and
              B = CUE * (I - kl*DOC) / ((1 - CUE) * kmm * st)         (C balance: inputs = respiration + leaching)
  MAOC (M):   <s^0.5>*klm*DOC*(1 - M/Qmax) = kld*M/Qmax  ->  M = Qmax * x / (kld + x),  x = klm*<s^0.5>*DOC
  AGG  (A) and POC (P), solved together (f = st*<sw> cancels in the aggregate balance):
              vpa*P/(P+kpa)*(1 - A/amax) = kb*A + Fal
              pi*Fi/f = Fal + vpl*P/(kpl+P)*B/(kpe+B),   Fal = val*(A/1000)/(kal+A/1000)*B/(kae+B)
              POC has a steady state only while y = pi*Fi/(f*vpl*B/(kpe+B)) < 1 (P = kpl*y/(1-y) for Fal ~ 0).

Procedure (A, P, DOC and B do not depend on kld or klm; MAOC depends only on the ratio klm/kld):
  1. KDOC from the DOC share of observed SOC (kdoc_for_doc_share; KDOC = 38 gives a mean of ~1.2%).
  2. kld from the MAOC turnover: desorption is linear in M, so turnover M/Fld = Qmax/kld; with the
     14C-based estimate of 709 yr (Feng et al. 2016, as cited in Abramoff et al. 2018), kld = mean(Qmax)/(365*709)
     (kld_for_turnover). Steady-state SOC cannot constrain this rate.
  3. klm by least squares against observed NT SOC, with amax adjusted jointly so that the simulated soil has
     the measured non-MAOM share, mean (SOC_sim - M)/SOC_sim = 27% (observed MAOM median 73%,
     Abramoff et al. 2022). klm is the only parameter fitted to SOC: the data constrain one group,
     klm*KDOC/kld, through MAOC saturation. Converges in 2-3 iterations (calibrate(..., tau_years=709)).
  REVISION: steps 2-3 replace the earlier two-step version (fit kld at klm = 0.2, then scale klm and kld
  together to the turnover with scale_to_turnover); both give the same klm/kld, rates and steady state.
Guards: MBC <= 5% of SOC, and POC margin y <= 0.9 at every site (otherwise the optimizer can reach
the observed SOC at a site by pushing POC towards its singularity).

Checked against the hourly model (millennial_nt.check_sites): SOC within ~1% at all sites;
at the earlier least-squares vector, A, M, DOC and B within 0.5% and P within 16%.
Approximation: pool sizes are treated as constant within the year while moisture varies (time-averaged factors).
"""
import json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import brentq, fsolve, least_squares
import millennial_nt as mnt

HI = 0.45            # harvest index, as hard-coded in millennial_nt.litter_f
SUBSAMPLE = 6        # hours between moisture samples used for the uptake average (speed only)


@njit(cache=True)
def _moisture_series(rain, fixed, A):
    """Hourly relative soil moisture s and leakage amount lk from the model's own water balance,
    with porosity and structural Ks evaluated at aggregate C = A (held constant)."""
    sh, sw_, sstar, emax, ew, zr, rstar = fixed[26], fixed[27], fixed[28], fixed[29], fixed[30], fixed[31], fixed[32]
    kstex, kstot, phitex, phitot, m_prime, m = fixed[33], fixed[34], fixed[35], fixed[36], fixed[37], fixed[38]
    alpha1, beta1, alpha2, beta2 = fixed[39], fixed[40], fixed[41], fixed[42]
    ksstrp = mnt.ksstr(kstex, kstot, A, alpha1, beta1)
    phi = phitex + mnt.phistr(phitot, phitex, A, alpha2, beta2)
    n = rain.shape[0]
    s_out = np.empty(n)
    lk_out = np.empty(n)
    s = 0.5
    for h in range(n):
        out = mnt.swb_f(s, rain[h], 0.0, sh, sw_, sstar, emax, ew, phi, zr, rstar, phitex, kstex, m_prime, ksstrp, m, 1.0 / 24.0)
        s = out[3]
        s_out[h] = s
        lk_out[h] = out[5]
    return s_out, lk_out, phi


def site_coefficients(settings, A_by_site=None):
    """Time-averaged coefficients per site. A_by_site: aggregate C used for porosity (default 0.92*amax)."""
    data = mnt.prepare(settings)
    amax = settings["original"]["amax"]
    out = {}
    for site, (fixed, rain, npp, _) in data.items():
        p = dict(zip(mnt.FIXED_NAMES, fixed))
        A = (A_by_site or {}).get(site, 0.92 * amax)
        s, lk, phi = _moisture_series(rain, fixed, A)
        sT = mnt.st(p["t1"], p["t2"], p["t3"], p["t4"], p["t"], p["t_ref"])
        swv = 1.0 / (1.0 + p["w1"] * np.exp(-p["w2"] * (s - p["sp"]) / (p["sfc"] - p["sp"])))
        ss = s[::SUBSAMPLE]
        c = phi ** (p["a_star"] * (p["ms_star"] - p["ns_star"])) * (ss * phi) ** (p["a_star"] * p["ns_star"])
        O = 0.209 * (phi - ss * phi) ** (4 / 3) * phi ** (p["mg_star"] - p["ng_star"]) * (ss * phi - phi) ** p["ng_star"]
        npp_d = settings["sites"][site]["annual_avg_npp"] / 365.0
        Fi = p["p_dec"] * (1 - HI) * (1 - p["pnpp"]) * npp_d          # steady litter-derived input, g C m-2 d-1
        out[site] = dict(p=p, sT=sT, fs=sT * swv.mean(), c=c, hO=O / (O + p["KO"]),
                         kl=np.mean(lk / (phi * s * p["zr"])),          # effective DOC leaching rate, as coded (d-1)
                         sqrt_s=np.mean(np.sqrt(s)),                     # <Sw,D> for V2 adsorption
                         IP=p["pi"] * Fi, ID=(1 - p["pi"]) * Fi + p["pnpp"] * npp_d)
    return out


def steady_state(C, th):
    """Steady-state pools (g C m-2) for one site; th: parameter dict (PARAMETERS). None if no steady state."""
    p = C["p"]
    g = lambda D: np.mean(D * C["c"] / (D * C["c"] + p["KDOC"]) * C["hO"])
    target = th["kmm"] / (th["CUE"] * th["vlm"])
    if g(1e7) <= target:                               # microbes cannot persist (collapse)
        return None
    DOC = brentq(lambda D: g(D) - target, 1e-9, 1e7)
    B = th["CUE"] * (C["IP"] + C["ID"] - C["kl"] * DOC) / ((1 - th["CUE"]) * th["kmm"] * C["sT"])
    if B <= 0:
        return None
    x = p["klm"] * C["sqrt_s"] * DOC
    M = p["Qmax"] * x / (th["kld"] + x)
    bp, be = B / (th["kpe"] + B), B / (p["kae"] + B)
    def eqs(z):
        P, A = np.exp(z)
        Fal = p["val"] * (A / 1000) / (th["kal"] + A / 1000) * be
        return [th["vpa"] * P / (P + th["kpa"]) * (1 - A / th["amax"]) - p["kb"] * A - Fal,
                C["IP"] / C["fs"] - Fal - th["vpl"] * P / (th["kpl"] + P) * bp]
    z, _, ier, _ = fsolve(eqs, np.log([150.0, 0.9 * th["amax"]]), full_output=True, xtol=1e-10)
    if ier != 1 or np.abs(eqs(z)).max() > 1e-6:
        return None
    P, A = np.exp(z)
    y = C["IP"] / C["fs"] / (th["vpl"] * bp)
    return dict(A=A, P=P, M=M, DOC=DOC, B=B, SOC=A + P + M + DOC + B, POC_margin_y=y)


def all_sites(coeffs, th):
    return {s: steady_state(C, th) for s, C in coeffs.items()}


def _observed(settings):
    sites = list(settings["sites"])
    return sites, np.array([settings["sites"][s]["observed_soc"] for s in sites], dtype=float)


def kdoc_for_doc_share(settings, coeffs, doc_share=0.012):
    """Step 1 (before calibration). KDOC giving a mean DOC/SOC_obs share of doc_share.
    DOC is set by the microbial equilibrium alone, so this does not depend on kld or amax.
    Observed DOC is 0.1-3% of SOC (Guo et al. 2020, cited in Abramoff et al. 2022); KDOC = 38 gives ~1.2%.
    KDOC does not change the SOC fit: kld compensates exactly (MAOC depends on klm*KDOC/kld)."""
    sites, obs = _observed(settings)
    th = {k: float(settings["original"][k]) for k in mnt.PARAMETERS}
    def share(K):
        for s in sites: coeffs[s]["p"]["KDOC"] = K
        pools = all_sites(coeffs, th)
        if any(v is None for v in pools.values()):     # e.g. leaching of a large DOC pool exceeding inputs
            return np.inf
        return np.mean([pools[s]["DOC"] / o for s, o in zip(sites, obs)])
    K = brentq(lambda K: share(K) - doc_share, 1.0, 190.0)
    for s in sites: coeffs[s]["p"]["KDOC"] = K
    return K


def mean_qmax(coeffs):
    """Mean Qmax over sites (g C m-2)."""
    return float(np.mean([C["p"]["Qmax"] for C in coeffs.values()]))


def kld_for_turnover(coeffs, tau_years):
    """kld (g C m-2 d-1) giving a mean MAOC turnover of tau_years.
    Desorption is linear in M (Fld = kld*M/Qmax), so MAOC turnover M/Fld = Qmax/kld at any M, in or out of
    steady state; with one global kld it is taken at the mean Qmax over sites."""
    return mean_qmax(coeffs) / (365.0 * tau_years)


def _set_klm(coeffs, klm):
    for C in coeffs.values():
        C["p"]["klm"] = klm


# def calibrate(settings, nonmaom_target=0.27, mbc_max=0.05, y_max=0.9, coeffs=None, verbose=True):
def calibrate(settings, nonmaom_target=0.27, mbc_max=0.05, y_max=0.9, coeffs=None, verbose=True, tau_years=None):
    """Earlier NT calibration, kept for reference (the default is calibrate_saturation).
    Least squares on SOC (g C m-2), with amax adjusted jointly so that the
    mean simulated non-MAOM share, (SOC_sim - M)/SOC_sim, equals nonmaom_target (observed MAOM median
    73% of SOC, Abramoff et al. 2022).
    tau_years given (default in __main__: 709 yr, 14C MAOC turnover): kld is fixed by the turnover
      (kld_for_turnover) and klm is fitted to SOC. Steady-state SOC constrains only klm/kld and the turnover
      only kld, so the two data sources inform separate parameters and one step returns both rates.
    tau_years None (earlier two-step procedure): kld is fitted at the klm in settings; scale_to_turnover
      then rescales both (gives the same klm/kld and the same result).
    Returns (theta, pools by site, metrics); theta includes 'klm'."""
    sites, obs = _observed(settings)
    th = {k: float(settings["original"][k]) for k in mnt.PARAMETERS}
    coeffs = coeffs or site_coefficients(settings)
    # REVISION: the fitted rate is klm when the turnover fixes kld, otherwise kld (as before)
    # lo, hi = np.log(settings["bounds"]["kld"])
    if tau_years is not None:
        th["kld"] = kld_for_turnover(coeffs, tau_years)
        fit_name = "klm"
        th["klm"] = float(settings["shared"]["klm"])
    else:
        fit_name = "kld"
        th["klm"] = float(next(iter(coeffs.values()))["p"]["klm"])
    lo, hi = np.log(settings["bounds"][fit_name])

    def apply(t, value):
        t[fit_name] = value
        if fit_name == "klm":
            _set_klm(coeffs, value)            # klm enters the solver through the site coefficients

    def residuals(z, th0):
        # t = dict(th0, kld=float(np.exp(z[0])))
        t = dict(th0); apply(t, float(np.exp(z[0])))
        pools = all_sites(coeffs, t)
        if any(v is None for v in pools.values()):
            return np.full(len(sites) + 2, 1e4)
        soc = np.array([pools[s]["SOC"] for s in sites])
        mbc = max(pools[s]["B"] / pools[s]["SOC"] for s in sites)
        ymax = max(pools[s]["POC_margin_y"] for s in sites)
        return np.concatenate([soc - obs, [1e5 * max(0.0, mbc - mbc_max), 1e5 * max(0.0, ymax - y_max)]])

    for it in range(20):
        # fits = [least_squares(residuals, [np.clip(np.log(th["kld"]) + j, lo + 1e-3, hi - 1e-3)], args=(th,),
        #                       bounds=(lo, hi), diff_step=1e-3) for j in (0.0, 1.0, -1.0)]
        # th["kld"] = float(np.exp(min(fits, key=lambda f: f.cost).x[0]))
        fits = [least_squares(residuals, [np.clip(np.log(th[fit_name]) + j, lo + 1e-3, hi - 1e-3)], args=(th,),
                              bounds=(lo, hi), diff_step=1e-3) for j in (0.0, 1.0, -1.0)]
        apply(th, float(np.exp(min(fits, key=lambda f: f.cost).x[0])))
        pools = all_sites(coeffs, th)
        # aggregate stock implied by the target share, given the simulated small pools (A ~ proportional to amax)
        A_target = np.mean([(nonmaom_target - (q["P"] + q["DOC"] + q["B"]) / q["SOC"]) * q["SOC"] for q in pools.values()])
        new_amax = th["amax"] * A_target / np.mean([q["A"] for q in pools.values()])
        if verbose:
            share = np.mean([1 - q["M"] / q["SOC"] for q in pools.values()])
            print(f"iter {it}: amax {th['amax']:.0f}, klm {th['klm']:.4g}, kld {th['kld']:.4g}, "
                  f"simulated non-MAOM share {100 * share:.1f}%")
        if abs(new_amax - th["amax"]) < 1.0:
            break
        th["amax"] = float(new_amax)
    soc = np.array([pools[s]["SOC"] for s in sites])
    r = soc - obs
    metrics = dict(R2=1 - np.sum(r ** 2) / np.sum((obs - obs.mean()) ** 2), RMSE=float(np.sqrt(np.mean(r ** 2))),
                   max_POC_margin_y=max(q["POC_margin_y"] for q in pools.values()),
                   MAOC_turnover_years=mean_qmax(coeffs) / th["kld"] / 365.0)
    return th, pools, metrics


def calibrate_saturation(settings, sat_target=None, tau_years=None, iters=3, verbose=True):
    """Default NT calibration (steps 2-4 of the module docstring).
    kld from the MAOC turnover (tau_years; default settings["tau_MAOC_years"] = 709 yr),
    klm so that mean M/Qmax over sites = sat_target (default settings["MAOC_saturation_target"] = 0.31,
    cropland mean, Georgiou et al. 2022), and amax by least squares against observed NT SOC.
    Returns (theta incl. 'klm', pools by site, metrics)."""
    sat_target = settings["MAOC_saturation_target"] if sat_target is None else sat_target
    tau_years = settings["tau_MAOC_years"] if tau_years is None else tau_years
    sites, obs = _observed(settings)
    amax = float(settings["original"]["amax"])
    lo, hi = np.log(settings["bounds"]["amax"])
    for it in range(iters):
        s2 = json.loads(json.dumps(settings)); s2["original"]["amax"] = amax
        coeffs = site_coefficients(s2)                 # moisture coefficients depend weakly on amax (porosity)
        th = {k: float(s2["original"][k]) for k in mnt.PARAMETERS}
        th["kld"] = kld_for_turnover(coeffs, tau_years)

        def saturation(klm):
            _set_klm(coeffs, klm)
            p = all_sites(coeffs, th)
            return np.mean([p[s]["M"] / coeffs[s]["p"]["Qmax"] for s in sites])
        klm = brentq(lambda k: saturation(k) - sat_target, *settings["bounds"]["klm"])
        _set_klm(coeffs, klm)

        def residuals(z):
            p = all_sites(coeffs, dict(th, amax=float(np.exp(z[0]))))
            if any(v is None for v in p.values()):
                return np.full(len(sites), 1e4)
            return np.array([p[s]["SOC"] for s in sites]) - obs
        amax = float(np.exp(least_squares(residuals, [np.clip(np.log(amax), lo + 1e-3, hi - 1e-3)],
                                          bounds=(lo, hi), diff_step=1e-3).x[0]))
        if verbose:
            print(f"pass {it}: klm {klm:.5g}, kld {th['kld']:.5g}, amax {amax:.0f}")
    th.update(amax=amax, klm=klm)
    pools = all_sites(coeffs, th)
    soc = np.array([pools[s]["SOC"] for s in sites]); r = soc - obs
    metrics = dict(R2=1 - np.sum(r ** 2) / np.sum((obs - obs.mean()) ** 2), RMSE=float(np.sqrt(np.mean(r ** 2))),
                   MAOC_saturation=np.mean([pools[s]["M"] / coeffs[s]["p"]["Qmax"] for s in sites]),
                   MAOC_share=np.mean([pools[s]["M"] / pools[s]["SOC"] for s in sites]),
                   aggregate_share=np.mean([pools[s]["A"] / pools[s]["SOC"] for s in sites]),
                   MBC_share_max=max(pools[s]["B"] / pools[s]["SOC"] for s in sites),
                   max_POC_margin_y=max(q["POC_margin_y"] for q in pools.values()),
                   MAOC_turnover_years=mean_qmax(coeffs) / th["kld"] / 365.0)
    return th, pools, metrics


def scale_to_turnover(settings, klm, kld, tau_years=709.0):
    """Step 3. Scale klm and kld by the same factor so that MAOC turnover, mean(Qmax)/kld, equals tau_years.
    The steady state depends only on klm/kld and is unchanged; only the MAOC exchange rate (the dynamics) changes.
    Default 709 yr: 14C-based MAOC turnover (Feng et al. 2016, as cited in Abramoff et al. 2018).
    Returns (klm, kld)."""
    data = mnt.prepare(settings)
    q_mean = np.mean([dict(zip(mnt.FIXED_NAMES, d[0]))["Qmax"] for d in data.values()])
    f = (q_mean / kld / 365.0) / tau_years
    return klm * f, kld * f


def sensitivity(coeffs, th, params, rel_step=0.01):
    """Relative sensitivities d ln SOC_i / d ln theta_j at th (rows: sites)."""
    sites = list(coeffs)
    base = np.log([all_sites(coeffs, th)[s]["SOC"] for s in sites])
    cols = []
    for k in params:
        t = dict(th); t[k] *= 1 + rel_step
        cols.append((np.log([all_sites(coeffs, t)[s]["SOC"] for s in sites]) - base) / np.log(1 + rel_step))
    return np.array(cols).T


def collinearity_index(S):
    """Brun et al. (2001) collinearity index gamma of a sensitivity matrix (as FME::collin)."""
    X = S / np.linalg.norm(S, axis=0)
    return 1.0 / np.sqrt(np.linalg.eigvalsh(X.T @ X).min())


if __name__ == "__main__":
    settings = json.loads(Path("settings-checking.json").read_text())
    # th, pools, metrics = calibrate(settings)
    # print({k: round(v, 3) for k, v in metrics.items()}, "kld =", round(th["kld"], 4), "amax =", round(th["amax"]))
    # klm, kld = scale_to_turnover(settings, settings["shared"]["klm"], th["kld"])
    # print(f"for a 709-yr MAOC turnover: klm = {klm:.6g}, kld = {kld:.6g} (same steady state)")
    # th, pools, metrics = calibrate(settings, tau_years=settings["tau_MAOC_years"])
    # REVISION: kld from the MAOC turnover, klm from 31% cropland MAOC saturation, amax fitted to NT SOC
    th, pools, metrics = calibrate_saturation(settings)
    print({k: round(v, 3) for k, v in metrics.items()},
          f"klm = {th['klm']:.6g}, kld = {th['kld']:.6g}, amax = {th['amax']:.0f}")
    for s, q in pools.items():
        print(s, {k: round(v, 1) for k, v in q.items()})
