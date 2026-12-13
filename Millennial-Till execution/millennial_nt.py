"""NT-only coupled Millennial-Till calculations.

Equations follow the supplied models. Dictionary outputs are represented by
fixed-order tuples for compiled hourly calculation; no fast-math is used.
Original DOC leaching receives the hourly lk amount, as requested. This first-stage check runs no optimization or MCMC.

REVISION (Dec 2026) -- changes are marked "# REVISION:"; the replaced lines are kept, commented out.
  1. Mineral sorption follows Millennial V2 (Abramoff et al. 2022, Eqs. 9 and 12):
     adsorption  Flm = Sw,D * klm * DOC * (1 - M/Qmax),  with Sw,D = (theta/phi)^0.5 = s^0.5
     desorption  Fld = kld * M / Qmax                      (no temperature/moisture scalar)
     kld is a new parameter, set from the MAOC turnover (item 4).
  2. Qmax = zr * BD * (clay+silt) * pc, pc = 0.48 g C kg-1 soil per % clay+silt
     (Georgiou et al. 2022, low-activity minerals), computed in prepare() from site texture.
  3. KDOC (190 -> 38) and kae (24 -> 4.8) are set from the DOC share of SOC (~1.2%, observed 0.1-3%).
  4. NT calibration from independent data (millennial_steady_state.calibrate_saturation):
     - kld from the MAOC turnover: desorption is linear in M, so turnover = Qmax/kld; 709 yr (14C; Feng et al. 2016,
       as cited in Abramoff et al. 2018) gives kld = mean(Qmax)/(365*709) = 0.03595.
     - klm from cropland MAOC saturation: mean M/Qmax = 0.31 (Georgiou et al. 2022) gives klm = 0.00049.
     - amax (2000 -> 1927) fitted to observed NT SOC. Check: MOC/SOC = 0.58 (Georgiou et al. 2022: 0.66 +/- 0.13).
     Spin-ups need several thousand years.
  5. step() takes the tillage intensity TI as an argument (0 under NT), so CT can be run (millennial_ct.py).
  6. The CT mixing efficiency EF (fraction of surface residue moved to POC at each tillage event) is read from
     settings["shared"] instead of being hard-coded in litter_f, and set to 0.7 (was 0.5), within measured residue
     burial for conventional implements (moldboard plow 0.9-1.0, disk 0.4-0.9, chisel 0.2-0.5).
  The time-averaged analytical steady state and the calibration are in millennial_steady_state.py.
"""
from pathlib import Path
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from numba import njit

# PARAMETERS = ['vlm', 'kmm', 'amax', 'CUE', 'vpa', 'vpl', 'kpa', 'kpl', 'kal', 'kpe']
# REVISION: kld (desorption rate) appended; set from the MAOC turnover. klm (in settings "shared") is set from MAOC saturation.
PARAMETERS = ['vlm', 'kmm', 'amax', 'CUE', 'vpa', 'vpl', 'kpa', 'kpl', 'kal', 'kpe', 'kld']
POOL_NAMES = ["A", "P", "M", "DOC", "B", "L"]
DIAGNOSTIC_NAMES = ["phi", "ksstr", "Fa", "Fpa", "Flb", "Fl", "Flm", "Fpl", "Fbm", "Fld", "Fal", "lk", "npp_", "Fi", "Flpom", "decomp", "Rain", "CI", "Q", "ET", "Ksat", "VWC"]

@njit(cache=True, error_model="numpy")
def canopy(rain, rstar):
    """
    Returns the amount of water intercepted by the vegetation canopy
    """
    if rain <= rstar:
        return rain
    else:
        return rstar


@njit(cache=True, error_model="numpy")
def troughfall(rain, rstar):
    return rain - canopy(rain, rstar)


@njit(cache=True, error_model="numpy")
def evapotranspiration(s, sh, sw, sstar, emax, ew):
    """
    Computes evapotranspiration
    Parameters
    ----------
        s: soil moisture
        sh: soil moisture at hygroscopic point
        sw: soil moisture at wilting point
        sstar: soil moisture where ET decreases with s
        ew: evaporation rate
        emax: maximum evapotranspiration rate
    """
    if s <= sh:
        et = 0
    elif sh < s <= sw:
        et = ew * (s - sh) / (sw - sh)
    elif sw < s <= sstar:
        et = ew + (emax - ew) * (s - sw) / (sstar - sw)
    else:
        et = emax
    return et

@njit(cache=True, error_model="numpy")
def leakage_carbon(s, sh, phitex, phi, kstex, m_prime, ksstr, m):
    """
    Compute the total leakage given the soil conditions based on carbon dynamics
    Parameters
    ----------
    s: soil moisture
    sh: soil moisture at hygroscopic point
    phitex: textural porosity
    phi : total porosity
    kstex : textural hydraulic conductivity
    m_prime : shape parameter
    ksstr : structural hydraulic conductivity
    m : shape parameter
    """
    s_m = phitex / phi
    if s <= s_m:
        se_prime = (s - sh) / (s_m - sh)
        y = kstex * (se_prime ** 0.5 * (1 - (1 - se_prime ** (1 / m_prime)) ** m_prime) ** 2)
    else:
        se = (s - s_m) / (1 - s_m)
        y = kstex + ksstr * (se ** 0.5 * (1 - (1 - se ** (1 / m)) ** m) ** 2)
        pass
    return y
    '\n    s_m = phitex / phi\n\n    if s <= sh:\n        y = 0.0\n\n    elif s <= s_m:\n        se_prime = np.clip((s - sh) / (s_m - sh), 0, 1)\n        y = kstex * ((se_prime ** 0.5) * (1 - (1 - se_prime ** (1 / m_prime)) ** m_prime) ** 2)\n\n    else:\n        se = np.clip((s - s_m) / (1 - s_m), 0, 1)\n        y = kstex + ksstr * ((se ** 0.5) * (1 - (1 - se ** (1 / m)) ** m) ** 2)\n\n    return y\n'

@njit(cache=True, error_model="numpy")
def swb_f(s, rain, npp, sh, sw, sstar, emax, ew, phi, zr, rstar, phitex, kstex, m_prime, ksstr, m, dt):
    """One water-balance calculation per hour, with no internal substeps."""
    swc = phi * zr
    ci = canopy(rain, rstar)
    tf = rain - ci
    s = s + tf / swc
    if s > 1:
        q = (s - 1) * swc
        s = 1.0
    else:
        q = 0.0
    et = evapotranspiration(s, sh, sw, sstar, emax, ew) * dt
    lk = leakage_carbon(s, sh, phitex, phi, kstex, m_prime, ksstr, m) * dt
    s = s - (et + lk) / swc
    return (rain, ci, q, s, et, lk, npp)

@njit(cache=True, error_model="numpy")
def st(t1, t2, t3, t4, t, t_ref):
    """
    Computes temperature scalar of daily time-step version of Century model
    Parameters
    ----------
        t1: x-axis location of inflection point
        t2: y-axis location of inflection point
        t3: distance from maximum point to minimum point
        t4: Slope of line at inflection point
         t:  Current temperature
        t_ref : Reference temperature of temperature scalar
    """
    stt = (t2 + t3 / 3.14 * np.arctan(3.14 * t4 * (t - t1))) / (t2 + t3 / 3.14 * np.arctan(3.14 * t4 * (t_ref - t1)))
    return stt

@njit(cache=True, error_model="numpy")
def sw(w1, w2, s, sfc, sp):
    """
    Computes moisture scalar of daily time-step version of Century model
    Parameters
    ----------
        w1 : empirical parameter
        w2 : emperical parameter
    """
    sww = 1 / (1 + w1 * np.exp(-w2 * (s - sp) / (sfc - sp)))
    return sww

@njit(cache=True, error_model="numpy")
def agg_break_POM(kb, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp, A):
    """
    Computes aggregate Carbon breakdown to POM
    Parameters
    ----------
         Kb : rate of carbon breakdown
         A :  aggregated carbon
        st : temperature scalar taken from daily version of Century model
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    sww = sw(w1, w2, s, sfc, sp)
    Fa = kb * stt * sww * A
    return Fa

@njit(cache=True, error_model="numpy")
def agg_form_POM(vpa, P, kpa, A, amax, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp):
    """
    Computes Formation of Aggregate C from POM
    Parameters
    ----------
        Vpa: maximum rate of aggregate formation
         P: POM
         Kpa : half-saturation constant of aggregate formation
         A : aggregated carbon
        Amax: Maximum capacity of Carbon in soil aggregates
        st : temperature scalar taken from daily version of Century model
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    sww = sw(w1, w2, s, sfc, sp)
    Fpa = vpa * stt * sww * (P / (P + kpa)) * (1 - A / amax)
    return Fpa

@njit(cache=True, error_model="numpy")
def POM_dec_DOC(vpl, P, kpl, kpe, B, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp):
    """
    Computes depolymerization of POM into DOC
    Parameters
    ----------
        Vpl: maximum rate of POM decomposition
         P: POM
         Kpl : half-saturation constant
         B : microbial biomass carbon
        Kpe: half-saturation constant of microbial control on POM mineralization
        st : temperature scalar
        sw : moisture scalar
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    sww = sw(w1, w2, s, sfc, sp)
    Fpl = vpl * stt * sww * (P / (kpl + P)) * (B / (kpe + B))
    return Fpl

@njit(cache=True, error_model="numpy")
def A_dec_DOC(val, A, kal, kae, B, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp):
    """
    Computes depolymerization of A into DOC
    Parameters
    ----------
        Val: maximum rate of A depolymerization
         A : aggregated carbon 
         Kal : half-saturation constant
         B : microbial biomass carbon
        Kae: half-saturation constant of microbial control on A mineralization
        st : temperature scalar
        sw : moisture scalar
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    sww = sw(w1, w2, s, sfc, sp)
    Fal = val * stt * sww * (A * 0.001 / (kal + A * 0.001)) * (B / (kae + B))
    return Fal

@njit(cache=True, error_model="numpy")
def DOC_leaching(s, DOC, lk, phi, zr):
    """
    Computes leaching loss of DOC
    Parameters
    ----------
    DOC : Dissolved organic carbon
    lk is the leakage from the soil water balance model
    phi : total porosity
    zr : root zone depth
    """
    Fl = lk * DOC / (phi * s * zr)
    return Fl

@njit(cache=True, error_model="numpy")
def adsorption_DOC(klm, DOC, M, Qmax, s, t1, t2, t3, t4, t, t_ref, w1, w2, sfc, sp):
    """
    Computes adsorption of DOC to MAOM
    Parameters
    ----------
       klm : binding affinity based on pH
       Qmax : maximum sorption capacity
    """
    # sww = sw(w1, w2, s, sfc, sp)
    # stt = st(t1, t2, t3, t4, t, t_ref)
    # Flm = stt * sww * ((klm * Qmax * DOC - klm * DOC * M) / Qmax)
    # REVISION: Millennial V2 adsorption (Abramoff et al. 2022, Eq. 9): diffusion scalar
    # Sw,D = (theta/phi)^0.5 = s^0.5 only; no temperature scalar. Signature kept unchanged.
    swd = s ** 0.5
    Flm = swd * klm * DOC * (1.0 - M / Qmax)
    return Flm

@njit(cache=True, error_model="numpy")
# def desorption_DOC(M, Qmax):
def desorption_DOC(M, Qmax, kld):
    """
    Computes desorption of DOC to MAOM
    Parameters
    ----------
       M : mineral associated organic matter
       Qmax : maximum sorption capacity
       kld : desorption rate (g C m-2 d-1)   # REVISION: new, set from MAOC turnover
    """
    # Fld = M / Qmax
    # REVISION: Millennial V2 desorption (Eq. 12), Fld = Kld*M/Qmax; previously Kld was implicitly 1.
    Fld = kld * M / Qmax
    return Fld

@njit(cache=True, error_model="numpy")
def DOC_biomass(s, vlm, t1, t2, t3, t4, t, t_ref, a_star, ms_star, ns_star, mg_star, ng_star, DOC, KDOC, KO, phi, B):
    """
    Computes microbial uptake of DOC
    Parameters
    ----------
        vlm: potential uptake rate of DOC
        st : temperature scalar taken from daily version of Century model
        B : microbial biomass
        DOC : dissolved organic carbon
        Phi : total porosity
        a_star : SOC-microorganisms collocation factor
        ms_star : cementation exponent for DOC
        ns_star : saturation exponent for DOC
        mg_star : cementation exponent for oxygen
        ng_star : saturation exponent for oxygen
        KDOC : half-saturation constant for DOC
        KO :   half-saturation constant for oxygen        
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    Flb = vlm * stt * B * (DOC * phi ** (a_star * (ms_star - ns_star)) * (s * phi) ** (a_star * ns_star)) / (DOC * phi ** (a_star * (ms_star - ns_star)) * (s * phi) ** (a_star * ns_star) + KDOC) * (0.209 * (phi - s * phi) ** (4 / 3) * phi ** (mg_star - ng_star) * (s * phi - phi) ** ng_star / (0.209 * (phi - s * phi) ** (4 / 3) * phi ** (mg_star - ng_star) * (s * phi - phi) ** ng_star + KO))
    return Flb

@njit(cache=True, error_model="numpy")
def bio_MAOM(kmm, t1, t2, t3, t4, t, t_ref, B):
    """
    Computes Carbon flow from microbial biomass B to MAOM
    Parameters
    ----------
        kmm: adsorption rate of microbial biomass
        st : temperature scalar taken from daily version of Century model
        B  : microbial biomass
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    Fbm = kmm * stt * B
    return Fbm

@njit(cache=True, error_model="numpy")
# def litter_f(t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp, pnpp, L, NPP, NPP_c, klit, p_dec, TF, dt):
def litter_f(t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp, pnpp, L, NPP, NPP_c, klit, p_dec, TF, dt, EF):   # REVISION: EF passed in
    """
    Simulates surface residue dynamics
    Parameters:
    L : current litter C
    NPP : net primary productivity
    TF : tillage flag
    klit : decomposition rate of surface litter
    pnpp : Part of NPP which goes into DOC and remaining goes to litter layer
    TF : Tillage Flag
    EF : mixing efficiency of CT, fraction of surface residue moved to POC at each tillage event (SI Eq. Flpom)
    """
    stt = st(t1, t2, t3, t4, t, t_ref)
    sww = sw(w1, w2, s, sfc, sp)
    decomp = sww * stt * klit * L
    HI = 0.45
    NPP_c = (1 - pnpp) * NPP * dt + NPP_c
    if TF == 0 or TF == 2 or TF == 4:
        L = L - decomp * dt
        Fi = p_dec * decomp
        Flpom = 0
    elif TF == 1:
        L = L + (1 - HI) * NPP_c - decomp * dt
        Fi = p_dec * decomp
        # Flpom = 0.5 * L
        Flpom = EF * L   # REVISION: EF read from settings (0.7) instead of hard-coded 0.5
        L = L - Flpom
        NPP_c = 0
    elif TF == 3:
        L = L + (1 - HI) * NPP_c - decomp * dt
        Fi = p_dec * decomp
        NPP_c = 0
        Flpom = 0
    output = (Fi, L, NPP_c, Flpom, decomp)
    return output

@njit(cache=True, error_model="numpy")
def pom_f(pi, kb, t1, t2, t3, t4, t, t_ref, s, A, vpa, P, kpa, amax, vpl, kpl, kpe, B, w1, w2, sfc, sp, TF, TI, Fi, L, NPP_c, Flpom, dt):
    """
    Computes change in POM P with time
         pi : Proportion of C input allocated to POM
         Fi : C input from aboveground plant litter, root litter and root exudates
         pa : proportion of C in aggregate breakdown allocated to POM
         Fa : aggregate carbon formation from POM
         Fpa : aggregate carbon formation from POM
         Fpl : decomposition of POM into DOC
         TI : Tillage Intensity
    """
    Fa = agg_break_POM(kb, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp, A)
    Fpa = agg_form_POM(vpa, P, kpa, A, amax, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp)
    Fpl = POM_dec_DOC(vpl, P, kpl, kpe, B, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp)
    if TF == 1:
        TI_Calculated = TI
        P = (pi * Fi + Fa - Fpa - Fpl) * dt + P + TI_Calculated * A + Flpom
    else:
        P = (pi * Fi + Fa - Fpa - Fpl) * dt + P
    output = (Fa, Fpa, Fpl, P)
    return output

@njit(cache=True, error_model="numpy")
# def doc_f(vpl, vlm, P, kpl, kpe, A, DOC, klm, M, Qmax, B, a_star, ms_star, ns_star, mg_star, ng_star, KDOC, KO, phi, pi, s, t1, t2, t3, t4, t, t_ref, lk, zr, dt, kmm, pnpp, w1, w2, sfc, sp, val, kal, kae, Fi, L, NPP, TF):
# REVISION: kld added (desorption rate)
def doc_f(vpl, vlm, P, kpl, kpe, A, DOC, klm, M, Qmax, B, a_star, ms_star, ns_star, mg_star, ng_star, KDOC, KO, phi, pi, s, t1, t2, t3, t4, t, t_ref, lk, zr, dt, kmm, pnpp, w1, w2, sfc, sp, val, kal, kae, Fi, L, NPP, TF, kld):
    """
    Computes change in DOC with time
         pi : proportion of C input allocated to POM
         Fi : C input from aboveground plant litter, root litter and root exudates
         Fpl : decomposition of POM into DOC
         Fal : depolymerization of aggregate
         Fbm : turnover of microbial biomass
         Flb : uptake of DOC by microbial biomass
         Fl  : DOC leaching loss
         Flm : adsorption of DOC to MAOM 
         Fld : desorption of MAOM
    """
    Fl = DOC_leaching(s, DOC, lk, phi, zr)
    Fpl = POM_dec_DOC(vpl, P, kpl, kpe, B, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp)
    Fal = A_dec_DOC(val, A, kal, kae, B, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp)
    Flm = adsorption_DOC(klm, DOC, M, Qmax, s, t1, t2, t3, t4, t, t_ref, w1, w2, sfc, sp)
    Flb = DOC_biomass(s, vlm, t1, t2, t3, t4, t, t_ref, a_star, ms_star, ns_star, mg_star, ng_star, DOC, KDOC, KO, phi, B)
    Fbm = bio_MAOM(kmm, t1, t2, t3, t4, t, t_ref, B)
    # Fld = desorption_DOC(M, Qmax)
    Fld = desorption_DOC(M, Qmax, kld)   # REVISION
    DOC = (Fi * (1 - pi) + Fpl + Fal + Fbm - Flb - Fl - Flm + Fld + pnpp * NPP) * dt + DOC
    output = (Fl, Fpl, Fal, Flm, Flb, Fbm, Fld, DOC)
    return output

@njit(cache=True, error_model="numpy")
def agg_f(M, A, amax, s, vpa, P, kpa, kb, t1, t2, t3, t4, t, t_ref, w1, w2, sfc, sp, val, kal, kae, B, TF, TI, dt):
    """
    Computes change in A with time
         Fpa : decomposition of POM into DOC
         Fa : adsorption of DOC to MAOM
         Fal : uptake of DOC by microbial biomass
         TI : Tillage Intensity
    """
    Fpa = agg_form_POM(vpa, P, kpa, A, amax, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp)
    Fa = agg_break_POM(kb, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp, A)
    Fal = A_dec_DOC(val, A, kal, kae, B, t1, t2, t3, t4, t, t_ref, s, w1, w2, sfc, sp)
    if TF == 1:
        TI_Calculated = TI
        A = (-Fa + Fpa - Fal) * dt + A - A * TI_Calculated
    else:
        A = (-Fa + Fpa - Fal) * dt + A
    output = (Fpa, Fa, Fal, A)
    return output

@njit(cache=True, error_model="numpy")
# def maom_f(klm, DOC, M, Qmax, s, t1, t2, t3, t4, t, t_ref, B, A, w1, w2, sfc, sp, dt):
def maom_f(klm, DOC, M, Qmax, s, t1, t2, t3, t4, t, t_ref, B, A, w1, w2, sfc, sp, dt, kld):   # REVISION: kld added
    """
    Computes change in MAOM with time
         Flm : adsorption of DOC to MAOM
         Fld : desorption of MAOM
    """
    Flm = adsorption_DOC(klm, DOC, M, Qmax, s, t1, t2, t3, t4, t, t_ref, w1, w2, sfc, sp)
    # Fld = desorption_DOC(M, Qmax)
    Fld = desorption_DOC(M, Qmax, kld)   # REVISION
    M = (Flm - Fld) * dt + M
    output = (Flm, Fld, M)
    return output

@njit(cache=True, error_model="numpy")
def bio_f(DOC, vlm, B, a_star, ms_star, ns_star, mg_star, ng_star, KDOC, KO, kmm, t1, t2, t3, t4, t, t_ref, s, phi, CUE, dt):
    """
    Computes change in B with time
         CUE : carbon use efficiency
         Flb : adsorption of DOC to MAOM
         Fbm : carbon flow from microbial biomass to MAOM
    """
    Flb = DOC_biomass(s, vlm, t1, t2, t3, t4, t, t_ref, a_star, ms_star, ns_star, mg_star, ng_star, DOC, KDOC, KO, phi, B)
    Fbm = bio_MAOM(kmm, t1, t2, t3, t4, t, t_ref, B)
    B = (CUE * Flb - Fbm) * dt + B
    output = (Flb, Fbm, B)
    return output

@njit(cache=True, error_model="numpy")
def ksstr(kstex, kstot, A, alpha, beta):
    """
    Returns the structural hydraulic conductivity
    Parameters
    ----------
    kstex : textural hydraulic conductivity
    kstot : total hydraulic conductivity
    A : aggregated carbon
    alpha : shape parameter
    beta : shape parameter
    """
    y = kstot - (kstot - kstex) / (1 + (A / alpha) ** beta) - kstex
    return y

@njit(cache=True, error_model="numpy")
def phistr(phitot, phitex, A, alpha, beta):
    """
    Returns the structural porosity
    Parameters
    ----------
    phitot : total porosity
    phitex : textural porosity
    A : aggregated carbon
    alpha : shape parameter
    beta : shape parameter
    """
    y = phitot - (phitot - phitex) / (1 + (A / alpha) ** beta) - phitex
    return y

FIXED_NAMES = ['t1', 't2', 't3', 't4', 't_ref', 't', 'w1', 'w2', 'sfc', 'sp', 'klit', 'p_dec', 'pnpp', 'pi', 'kb', 'val', 'kae', 'klm', 'Qmax', 'a_star', 'ms_star', 'ns_star', 'mg_star', 'ng_star', 'KDOC', 'KO', 'sh', 'sw', 'sstar', 'emax', 'ew', 'zr', 'rstar', 'kstex', 'kstot', 'phitex', 'phitot', 'm_prime', 'm', 'alpha1', 'beta1', 'alpha2', 'beta2', 'EF']   # REVISION: EF appended last so existing indices are unchanged

@njit(cache=True, error_model="numpy")
# def step(state, rain, npp, theta, fixed, TF0):
def step_with_outputs(state, rain, npp, theta, fixed, TF0, TI):   # REVISION: tillage intensity TI passed in (0 under NT) so CT can be run
    A0, P0, M0, DOC0, B0, L0, s, NPP_c = state
    # vlm, kmm, amax, CUE, vpa, vpl, kpa, kpl, kal, kpe = theta
    vlm, kmm, amax, CUE, vpa, vpl, kpa, kpl, kal, kpe, kld = theta   # REVISION: kld added
    t1 = fixed[0]
    t2 = fixed[1]
    t3 = fixed[2]
    t4 = fixed[3]
    t_ref = fixed[4]
    t = fixed[5]
    w1 = fixed[6]
    w2 = fixed[7]
    sfc = fixed[8]
    sp = fixed[9]
    klit = fixed[10]
    p_dec = fixed[11]
    pnpp = fixed[12]
    pi = fixed[13]
    kb = fixed[14]
    val = fixed[15]
    kae = fixed[16]
    klm = fixed[17]
    Qmax = fixed[18]
    a_star = fixed[19]
    ms_star = fixed[20]
    ns_star = fixed[21]
    mg_star = fixed[22]
    ng_star = fixed[23]
    KDOC = fixed[24]
    KO = fixed[25]
    sh = fixed[26]
    sw = fixed[27]
    sstar = fixed[28]
    emax = fixed[29]
    ew = fixed[30]
    zr = fixed[31]
    rstar = fixed[32]
    kstex = fixed[33]
    kstot = fixed[34]
    phitex = fixed[35]
    phitot = fixed[36]
    m_prime = fixed[37]
    m = fixed[38]
    alpha1 = fixed[39]
    beta1 = fixed[40]
    alpha2 = fixed[41]
    beta2 = fixed[42]
    EF = fixed[43]   # REVISION: residue mixing efficiency
    dt = 1 / 24
    # TI = 0.0   # REVISION: now an argument
    ksstrp = ksstr(kstex, kstot, A0, alpha1, beta1)
    phistrp = phistr(phitot, phitex, A0, alpha2, beta2)
    phi = phitex + phistrp
    sol_swb = swb_f(s, rain, npp, sh, sw, sstar, emax, ew, phi, zr, rstar, phitex, kstex, m_prime, ksstrp, m, dt)
    sr = sol_swb[3]
    lk = sol_swb[5]
    NPP = sol_swb[6]
    lit = litter_f(s=sr, L=L0, NPP=NPP, NPP_c=NPP_c, TF=TF0, t1=t1, t2=t2, t3=t3, t4=t4, t_ref=t_ref, t=t, w1=w1, w2=w2, sfc=sfc, sp=sp, klit=klit, p_dec=p_dec, pnpp=pnpp, dt=dt, EF=EF)   # REVISION: EF
    Fi = lit[0]
    L_new = lit[1]
    NPP_c_new = lit[2]
    Flpom = lit[3]
    decomp = lit[4]
    pom = pom_f(s=sr, P=P0, A=A0, B=B0, dt=dt, TF=TF0, TI=TI, Fi=Fi, L=L_new, NPP_c=NPP_c_new, Flpom=Flpom, pi=pi, kb=kb, t1=t1, t2=t2, t3=t3, t4=t4, t_ref=t_ref, t=t, w1=w1, w2=w2, sfc=sfc, sp=sp, vpa=vpa, kpa=kpa, amax=amax, vpl=vpl, kpl=kpl, kpe=kpe)
    doc = doc_f(s=sr, P=P0, M=M0, B=B0, DOC=DOC0, A=A0, lk=lk, Fi=Fi, L=L_new, NPP=NPP, dt=dt, zr=zr, phi=phi, TF=TF0, vpl=vpl, vlm=vlm, kpl=kpl, kpe=kpe, val=val, kal=kal, kae=kae, klm=klm, Qmax=Qmax, a_star=a_star, ms_star=ms_star, ns_star=ns_star, mg_star=mg_star, ng_star=ng_star, KDOC=KDOC, KO=KO, pi=pi, t1=t1, t2=t2, t3=t3, t4=t4, t_ref=t_ref, t=t, w1=w1, w2=w2, sfc=sfc, kmm=kmm, sp=sp, pnpp=pnpp, kld=kld)   # REVISION: kld
    agg = agg_f(s=sr, M=M0, P=P0, A=A0, B=B0, dt=dt, TF=TF0, TI=TI, amax=amax, vpa=vpa, kpa=kpa, val=val, kal=kal, kae=kae, kb=kb, t1=t1, t2=t2, t3=t3, t4=t4, t_ref=t_ref, t=t, w1=w1, w2=w2, sfc=sfc, sp=sp)
    maom = maom_f(s=sr, DOC=DOC0, A=A0, M=M0, B=B0, dt=dt, klm=klm, Qmax=Qmax, t1=t1, t2=t2, t3=t3, t4=t4, t_ref=t_ref, t=t, w1=w1, w2=w2, sfc=sfc, sp=sp, kld=kld)   # REVISION: kld
    bio = bio_f(s=sr, DOC=DOC0, B=B0, dt=dt, phi=phi, vlm=vlm, a_star=a_star, ms_star=ms_star, ns_star=ns_star, mg_star=mg_star, ng_star=ng_star, KDOC=KDOC, KO=KO, t1=t1, t2=t2, t3=t3, t4=t4, t_ref=t_ref, t=t, CUE=CUE, kmm=kmm)
    L0 = L_new
    P0 = pom[3]
    DOC0 = doc[7]
    A0 = agg[3]
    M0 = maom[2]
    B0 = bio[2]
    Fa0 = pom[0]
    Fpa0 = pom[1]
    Flb0 = doc[4]
    Fl0 = doc[0]
    Flm0 = doc[3]
    Fpl0 = doc[1]
    Fbm0 = doc[5]
    Fld0 = maom[1]
    Fal0 = doc[2]
    Flm0 = maom[0]
    Fi0 = Fi
    NPP_c = NPP_c_new
    Flpom0 = Flpom
    decomp = decomp
    state_new = (A0, P0, M0, DOC0, B0, L0, sr, NPP_c)
    diagnostics = (phi, ksstrp, Fa0, Fpa0, Flb0, Fl0, Flm0, Fpl0, Fbm0,
                   Fld0, Fal0, lk, NPP, Fi0, Flpom0, decomp,
                   sol_swb[0], sol_swb[1], sol_swb[2], sol_swb[4], kstex + ksstrp, sr * phi)
    return state_new, diagnostics


@njit(cache=True, error_model="numpy")
def step(state, rain, npp, theta, fixed, TF0, TI):
    """Original state-only interface, retained for calibration and NT checks."""
    return step_with_outputs(state, rain, npp, theta, fixed, TF0, TI)[0]


@njit(cache=True, error_model="numpy")
def advance(state, rain, npp, theta, fixed, start_hour, years):
    """Advance complete years; retain annual means rather than hourly arrays."""
    annual = np.zeros((years, 8))
    for hour in range(years * 8760):
        i = start_hour + hour
        TF0 = 3 if i > 0 and i % 8760 == 0 else 4
        # state = step(state, rain[i % len(rain)], npp[i % 8760], theta, fixed, TF0)
        state = step(state, rain[i % len(rain)], npp[i % 8760], theta, fixed, TF0, 0.0)   # REVISION: NT, TI = 0
        # Report invalid states; do not clip pools or moisture to make them pass.
        for k in range(8):
            if not np.isfinite(state[k]) or state[k] < 0.0:
                return state, annual, i + 1
        if state[6] > 1.0:
            return state, annual, i + 1
        for k in range(8):
            annual[hour // 8760, k] += state[k] / 8760.0
    return state, annual, 0


def porosity(sand, phitex):
    """Maximum porosity calculated from site-specific sand and textural porosity."""
    return float(phitex * 10 ** (0.64 - 0.35 * sand ** 0.13))


def qmax(p):
    """REVISION: Qmax = zr * BD * (clay+silt %) * pc, with pc = 0.48 for low-activity minerals
    (48 mg C g-1 clay+silt, 95th quantile; Georgiou et al. 2022, Nat. Commun., doi:10.1038/s41467-022-31540-9)."""
    return float(p["zr"] * p["bulk_density"] * p["clay_silt"] * p["pc"])


def prepare(settings):
    """Generate one fixed rainfall block and one seasonal NPP year per site."""
    data = {}
    for index, (site, inputs) in enumerate(settings["sites"].items()):
        p = dict(settings["shared"], **inputs)
        p["phitot"] = porosity(p["sand"], p["phitex"])
        if not 0 < p["phitex"] <= p["phitot"] < 1:
            raise ValueError(f"{site}: invalid porosity inputs.")
        # REVISION: mineral sorption capacity from texture (Georgiou et al. 2022), replacing the
        # site-specific Qmax values: Qmax [g C m-2] = zr [m] * BD [kg m-3] * clay+silt [%] * pc [g C kg-1 %-1]
        p["Qmax"] = qmax(p)
        rng = np.random.RandomState(settings["seed"] + index)
        rain = np.zeros(settings["weather_years"] * 8760)
        # Same hourly event probability and exponential depth as poisson_process().
        for hour in range(len(rain)):
            if rng.uniform(0, 1) < p["rain_lbd"] / 24:
                rain[hour] = -p["rain_alpha"] * np.log(1 - rng.uniform(0, 1))
        shape = np.sin(np.pi * np.arange(365) / 365)
        daily_npp = p["annual_avg_npp"] * shape / np.sum(shape)
        npp = np.repeat(daily_npp, 24)
        initial = tuple(float(settings["initial"][k]) for k in [*POOL_NAMES, "s", "NPP_c"])
        data[site] = (np.array([p[k] for k in FIXED_NAMES], dtype=float), rain, npp, initial)
    return data


def predict_site(site, theta, data, settings):
    """Check six carbon pools over successive complete forcing windows."""
    fixed, rain, npp, state = data
    previous = None
    previous_moisture = np.nan
    passes = 0
    history = []
    relative = np.full(6, np.nan)
    drift = np.full(6, np.nan)
    means = np.full(8, np.nan)
    status = "Not_settled_by_limit"
    invalid_hour = 0
    block = settings["window_years"]
    for year in range(block, settings["max_years"] + 1, block):
        state, annual, invalid_hour = advance(state, rain, npp, theta, fixed, (year - block) * 8760, block)
        if invalid_hour:
            status = "Invalid_state"
            break
        means = annual.mean(axis=0)
        if previous is not None:
            difference = np.abs(means[:6] - previous[:6])
            relative = difference / np.maximum(np.abs(means[:6]), 1.0)
            drift = difference / block
            passed = (np.max(relative) <= settings["relative_pool_tolerance"]
                      and np.max(drift) <= settings["absolute_pool_drift"]
                      and abs(state[6] - previous_moisture) <= settings["moisture_tolerance"])
            passes = passes + 1 if passed and year >= settings["min_years"] else 0
        row = dict(Year=year, SOC=float(means[:5].sum()), Mean_Moisture=means[6], Endpoint_Moisture=state[6], Consecutive_Passes=passes)
        row.update(zip(POOL_NAMES, means[:6]))
        row.update({f"{k}_Change_Fraction": relative[i] for i, k in enumerate(POOL_NAMES)})
        row.update({f"{k}_Drift_gC_m2_year": drift[i] for i, k in enumerate(POOL_NAMES)})
        history.append(row)
        if passes >= settings["consecutive_passes"]:
            status = "Settled"
            break
        previous = means.copy()
        previous_moisture = state[6]
    row = dict(Site=site, Observed_SOC=settings["sites"][site]["observed_soc"],
               Simulated_SOC=float(means[:5].sum()) if not invalid_hour else np.nan,
               Status=status, Years_Run=year if not invalid_hour else invalid_hour / 8760,
               Max_Pool_Change_Fraction=float(np.max(relative)), Max_Pool_Drift_gC_m2_year=float(np.max(drift)),
               Mean_Moisture=float(means[6]) if not invalid_hour else np.nan, Invalid_Hour=int(invalid_hour))
    row.update(zip(POOL_NAMES, means[:6] if not invalid_hour else np.full(6, np.nan)))
    # An unresolved finite SOC is retained for diagnosis but is not a steady prediction.
    return row, history


def check_sites(output="05_NT_Check", workers=6, config_file=None):
    """Run the starting vector once at each site. No optimization is performed."""
    cfg_path = Path(config_file) if config_file else Path(__file__).with_name("settings.json")
    settings = json.loads(cfg_path.read_text())
    if settings["parameters"] != PARAMETERS:
        raise ValueError("Parameter names/order do not match the hourly model.")
    if settings["window_years"] % settings["weather_years"] or settings["max_years"] % settings["window_years"]:
        raise ValueError("Use complete weather blocks and complete averaging windows.")
    if settings["min_years"] < 1 or settings["max_years"] < settings["min_years"] or settings["consecutive_passes"] < 1:
        raise ValueError("Invalid settling settings.")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    theta = np.array([settings["original"][k] for k in PARAMETERS], dtype=float)
    bounds = np.array([settings["bounds"][k] for k in PARAMETERS], dtype=float)
    if not np.isfinite(theta).all() or np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
        raise ValueError("Starting values must be finite and inside the bounds.")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    (root / "settings.json").write_text(json.dumps(settings, indent=2))
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (root / "model_sha256.txt").write_text(digest + "\n")
    print("Preparing fixed rainfall and seasonal NPP; compiling hourly model...", flush=True)
    data = prepare(settings)
    np.savez_compressed(root / "forcing.npz", **{f"{site}_{name}": value for site, values in data.items() for name, value in zip(["fixed", "rain", "npp", "initial"], values)})
    parameter_table = pd.DataFrame(dict(Parameter=PARAMETERS, Original=theta, Lower_Bound=bounds[:, 0], Upper_Bound=bounds[:, 1]))
    parameter_table.to_csv(root / "Parameter_Settings.csv", index=False)
    site_table = []
    for site, values in data.items():
        p = dict(zip(FIXED_NAMES, values[0]))
        site_table.append(dict(Site=site, **settings["sites"][site], phitot=p["phitot"], Rainfall_mm_year=values[1].sum() / settings["weather_years"] * 1000))
    pd.DataFrame(site_table).to_csv(root / "Site_Inputs.csv", index=False)
    first = next(iter(data.values()))
    advance(first[3], first[1], first[2], theta, first[0], 0, 1)
    results = {}
    if workers == 1:
        for site, values in data.items():
            results[site] = predict_site(site, theta, values, settings)
            print(f"{site}: {results[site][0]['Status']}, {results[site][0]['Years_Run']:.0f} years", flush=True)
            pd.DataFrame(results[site][1]).to_csv(root / f"{site}_Settling.csv", index=False)
            pd.DataFrame([results[s][0] for s in data if s in results]).to_csv(root / "NT_Check.csv", index=False)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(data))) as pool:
            jobs = {pool.submit(predict_site, site, theta, values, settings): site for site, values in data.items()}
            for job in as_completed(jobs):
                site = jobs[job]
                results[site] = job.result()
                print(f"{site}: {results[site][0]['Status']}, {results[site][0]['Years_Run']:.0f} years", flush=True)
                pd.DataFrame(results[site][1]).to_csv(root / f"{site}_Settling.csv", index=False)
                pd.DataFrame([results[s][0] for s in data if s in results]).to_csv(root / "NT_Check.csv", index=False)
    summary = pd.DataFrame([results[site][0] for site in data])
    summary.to_csv(root / "NT_Check.csv", index=False)
    print("Results:", root.resolve(), flush=True)
    return summary
