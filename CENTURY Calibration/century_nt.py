"""Continuous NT, hourly coupled water-carbon model for all eight updated sites.
Fit kls, klm, ka, ks, kp globally. Surface residue carries over at harvest.
SOC accounting is defined in calibrate_century.py and includes both soil litters.
Original temperature, water, carbon transfer and density equations are preserved.
"""
import numpy as np
from numba import njit

POOLS = ['StrLitter', 'MetLitter', 'ACTIVE', 'SLOW', 'PASSIVE']
STATE = ['s', *POOLS, 'RSD', 'NPP_c', 'db', 'dbp']
KEYS = ['t', 'sfc', 'sw', 'sh', 'sstar', 'emax', 'ew', 'zr', 'rstar', 'kstex', 'kstot', 'phitex', 'phitot', 'm_prime', 'm', 'dbm', 'CS_Fr', 'pli', 'LigFrac',
        'c1', 'c2', 'plsa', 'psa', 'plma', 'ppa', 'plss', 'pap', 'psp']


@njit(cache=True)
def poisson_rain(n, lbd, alpha, seed):
    """Same draws/order as the uploaded marked-Poisson function, now seeded."""
    np.random.seed(seed)
    rain = np.zeros(n)
    for i in range(n):
        if np.random.uniform(0.0, 1.0) < lbd:
            rain[i] = -alpha * np.log(1 - np.random.uniform(0.0, 1.0))
    return rain


@njit(cache=True, error_model='numpy')
def density(active, slow, passive, db, dbm):
    # Uploaded bulkdensity() arithmetic, including its fixed 30 cm layer.
    stock = active / 100 + slow / 100 + passive / 100
    soc = (stock * 10 / (float(db) * 30)) / 10
    if soc >= 0 and soc < 5.8:
        return 100 / (soc * (1.724 / 0.244) + (100 - soc * 1.724) / dbm)
    return 0.244

@njit(cache=True)
def temperature_scalar(t):
    """Temperature scalar using site-specific temperature."""
    if t <= 35:
        return t / (t + np.exp(5.058 - 0.2504 * t))
    else:
        return 1 - 0.04 * t
    return numerator / denominator

@njit(cache=True, error_model='numpy')
def step(x, rain, npp, harvest, theta, p):
    """One full hourly water-carbon update. State order is given by STATE."""
    s, structural, metabolic, active, slow, passive, rsd, biomass, db, dbp = x
    kls, klm, ka, ks, kp = theta
    (t, sfc, sw, sh, sstar, emax, ew, zr, rstar, kstex, kstot, phitex, phitot, m_prime, m, dbm, cs_fr, pli, lignin, c1, c2, plsa, psa, plma, ppa, plss, pap, 
     psp) = p
    dt = 1 / 24

    # Fixed site-specific hydraulics, independent of SLOW.
    ksstr = kstot - kstex
    phi = phitot
    capacity = phi * zr

    # 2. Original hourly water balance: interception, runoff, ET and drainage.
    ci = rain if rain <= rstar else rstar
    s = s + (rain - ci) / capacity
    if s > 1:
        s = 1.0
    if s <= sh:
        et = 0.0
    elif s <= sw:
        et = ew * (s - sh) / (sw - sh)
    elif s <= sstar:
        et = ew + (emax - ew) * (s - sw) / (sstar - sw)
    else:
        et = emax
    sm = phitex / phi
    if s <= sm:
        se = (s - sh) / (sm - sh)
        leakage = kstex * (se**0.5 * (1 - (1 - se**(1 / m_prime))**m_prime)**2)
    else:
        se = (s - sm) / (1 - sm)
        leakage = kstex + ksstr * (se**0.5 * (1 - (1 - se**(1 / m))**m)**2)
    s = s - (et * dt + leakage * dt) / capacity

    # 3. Actual hourly moisture controls NT incorporation and decomposition.
    st = temperature_scalar(t)
    moisture = 1 / (1 + 30.0 * np.exp(-9.0 * s / sfc))
    cs = np.sqrt(st * moisture)  # Uploaded NT rule: OX=1, no X1 factor.
    x3 = 0.0 if s > 1.1 * sfc else 1.0

    # 4. Annual harvest and a single residue-to-litter transfer per hour.
    biomass = npp * dt + biomass
    if harvest:
        rsd = rsd + (1 - 0.45) * biomass
        biomass = 0.0
    f = rsd / (rsd + np.exp(4.59 - 0.00713 * rsd))
    fi_for_litter = cs * x3 * f * rsd
    rsd_new = rsd - fi_for_litter * dt

    # 5. Original NT carbon transfers; one common theta for every site.
    ftex = c1 - c2 * (cs_fr * 0.01)
    fls = structural * kls * st * moisture * np.exp(-3 * lignin)
    flm = metabolic * klm * st * moisture
    fa = active * ka * st * moisture * ftex
    fs = slow * ks * st * moisture
    fp = passive * kp * st * moisture
    new_structural = (pli * fi_for_litter - fls) * dt + structural
    new_metabolic = ((1 - pli) * fi_for_litter - flm) * dt + metabolic
    new_active = ((1 - lignin) * plsa * fls + fs * psa + flm * plma + fp * ppa - fa) * dt + active
    new_slow = (lignin * plss * fls + fa * (1 - ftex - pap) - fs) * dt + slow
    new_passive = (fa * pap + fs * psp - fp) * dt + passive

    # One soil-density calculation; NT plow density equals soil density.
    db_new = density(active, slow, passive, db, dbm)
    dbp_new = db_new
    return np.array([s, new_structural, new_metabolic, new_active, new_slow, new_passive, rsd_new, biomass, db_new, dbp_new])


@njit(cache=True)
def advance(x, rain, npp, theta, p, start_hour, years):
    """Advance all hours, returning annual state means without hourly storage."""
    annual = np.zeros((years, len(x)))
    for h in range(years * 8760):
        i = start_hour + h
        x = step(x, rain[i % len(rain)], npp[i % 8760],
                 i > 0 and i % 8760 == 0, theta, p)
        if not np.isfinite(x).all() or np.any(x[1:8] < 0) or x[0] < 0 or x[0] > 1:
            return x, annual, False
        annual[h // 8760] += x / 8760.0
    return x, annual, True

@njit(cache=True)
def advance_diagnostics(x, rain, npp, theta, p, start_hour, years):
    """Original hourly model, with additional annual diagnostics."""
    annual = np.zeros((years, len(x) + 3))
    dt = 1 / 24
    t, sfc = p[0], p[1]

    stt = temperature_scalar(t)

    for h in range(years * 8760):
        i = start_hour + h
        harvest = i > 0 and i % 8760 == 0
        NPP = npp[i % 8760]

        # Surface residue available before incorporation.
        RSD_surface = x[6]
        if harvest:
            RSD_surface += 0.55 * (x[7] + NPP * dt)

        # Run the existing hourly model without changing its equations.
        x = step(x, rain[i % len(rain)], NPP, harvest, theta, p)

        if (
            not np.isfinite(x).all()
            or np.any(x[1:8] < 0)
            or x[0] < 0
            or x[0] > 1
        ):
            return x, annual, False

        # Same moisture and incorporation equations as the NT model.
        sww = 1 / (1 + 30.0 * np.exp(-9.0 * x[0] / sfc))
        X3 = 0.0 if x[0] > 1.1 * sfc else 1.0
        F = RSD_surface / (
            RSD_surface + np.exp(4.59 - 0.00713 * RSD_surface)
        )
        Fi = np.sqrt(stt * sww) * X3 * F * RSD_surface

        year = h // 8760
        annual[year, :len(x)] += x / 8760.0
        annual[year, 10] += sww / 8760.0
        annual[year, 11] += stt * sww / 8760.0
        annual[year, 12] += Fi * dt

    return x, annual, True