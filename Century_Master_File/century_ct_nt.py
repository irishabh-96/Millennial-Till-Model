"""Accelerated CENTURY master model; original equations and harvest convention retained."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from Century_APEX import SITES
HOURS=8760
RATE_NAMES=['kls','klm','ka','ks','kp']
COLUMNS=['s','StrLitter','MetLitter','ACTIVE','SLOW','PASSIVE','NPP_c','RSD','Fi','Fa','Fs','Fp','Fls','Flm','npp_','CS','OX','X1','Bulk Density','Bulk Density Plow','WBMX','X3','F']
@njit(cache=True)
def canopy(rain, rstar):
    """
    Returns the amount of water intercepted by the vegetation canopy
    """
    if rain <= rstar:
        return rain
    else:
        return rstar

@njit(cache=True)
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

@njit(cache=True)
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
        y = kstex * ((se_prime ** 0.5) * (1 - (1 - se_prime ** (1 / m_prime)) ** m_prime) ** 2)
    else:
        se = (s - s_m) / (1 - s_m)
        y = kstex + ksstr * ((se ** 0.5) * (1 - (1 - se ** (1 / m)) ** m) ** 2)
        pass
    return y

@njit(cache=True)
def f_tex(c1, c2, CS_Fr):
    
    """
    Parameters:
    Ftex: Soil texture effect on decomposition of active pool
    c1 : Intercept of clay fraction relationship
    c2 : Slope of clay fraction relationship
    CS_Fr : percent of soil that is in the silt + clay fractions (in %)
    """
    Ftex = (c1 - (c2 * (CS_Fr * 0.01)))
    
    return Ftex

@njit(cache=True)
def st(t):
    """Temperature scalar using site-specific temperature."""
    if t <= 35:
        return t / (t + np.exp(5.058 - 0.2504 * t))
    else:
        return 1 - 0.04 * t

@njit(cache=True)
def sut(s, sfc):
    
    w1 = 30.0
    w2 = 9.0

    return 1.0 / (1.0 + w1 * np.exp(-w2 * s / sfc))

@njit(cache=True)
def ox(z5, TF):
    
    """
    ox: oxygen control on biological processes with soil depth
    z5 : depth (m) from soil surface to center of soil layer under consideration
    """
    if TF == 1 or TF == 2:
        OX =  1 - (0.9 * z5) / (z5 + np.exp(16.79 - 0.0196 * z5))
        
    else:
        OX = 1
    
    return OX

@njit(cache=True)
def bulkdensityplow(db, I_rate, rain, TF, dbp, SAN):   
    """
    lbd: frequency of rainfall event
    alpha: mean depth of rainfall event
    SAN: Percentage of Sand
    Z: depth of plow layer in (m)
    dbp0: bulk density of plow layer before tillage
    EF: Efficiency of tillage mixing
    """   
    Z = 0.3
    EF = 0.5
    
    if TF == 0 or TF == 3 or TF == 4:                          # no-tillage
        dbp = db
    
    elif TF == 1:
        dbp = dbp - (dbp - (0.667 * db))*EF
        
    elif TF == 2 and rain != 0:                  
        SZ = 0.2 * I_rate * (1 + (2 * SAN / (SAN + np.exp(8.597 - 0.075 * SAN)))) / (Z**0.6)
        F = SZ / (SZ + np.exp(3.92 - 0.0226 * SZ))
        dbp = dbp + F * (db - dbp)
        
    elif TF == 2 and rain == 0:                     # tillage + no rain  
        dbp = dbp
    
    return dbp

@njit(cache=True)
def x1(db, dbp, TF): 
    """
    x1: tillage control on residue decomposition
    db: Bulk Density
    dbp: Bulk density of plow layer
    """
    
    if TF == 0 or TF == 1 or TF == 2:
        X1 = np.exp(6.0 * (db - dbp))        
    else:
        X1 = 0
    return X1

@njit(cache=True)
def x3(s, sfc, TF):
    """Allow gradual CT/NT residue entry unless soil is too wet."""
    if TF == 2 or TF == 3 or TF == 4:
        if s > 1.1 * sfc:
            X3 = 0
        else:
            X3 = 1
    else:
        X3 = 0

    return X3

@njit(cache=True)
def cs(t, db, dbp, TF, sfc, z5, s):
    """
    cs: combined factor controlling biological processes
    stt : Temperature scalar
    sww : Water scalar
    ox: oxygen control on biological processes with soil depth
    x1: tillage control on residue decomposition
    """
    stt = st(t)
    sww = sut(s, sfc)
    OX = ox(z5, TF)
    X1 = x1(db, dbp, TF)
    
    if TF == 1 or TF == 2:
        CS = np.sqrt(stt * sww) * 0.8 * OX * X1
        CS = min(CS, 10)

    elif TF == 0:
        CS = 0
    
    else:
        CS = np.sqrt(stt * sww) * OX
        CS = CS
        
    return CS

@njit(cache=True)
def f_StrLitter(StrLitter, kls, t, LigFrac, s, sfc):
    """Structural litter decomposition flux."""
    stt = st(t)
    sww = sut(s, sfc)

    Fls = StrLitter * kls * stt * sww * np.exp(-3 * LigFrac)
    return Fls

@njit(cache=True)
def f_MetLitter(MetLitter, klm, t, s, sfc):    
    """
    Flm: Metabolic litter decomposition flux
    MetLitter : Structural Litter pool
    klm : Turnover rate of metabolic litter pool
    stt : Temperature scalar
    sww : Water scalar
    """
    stt = st(t)
    sww = sut(s, sfc)
    
    Flm = MetLitter * klm * stt * sww
    return Flm

@njit(cache=True)
def f_ACTIVE(ka, t, ACTIVE, c1, c2, CS_Fr, s, sfc):    
    """
    Fa: Active pool decomposition flux
    ACTIVE : Active pool
    ka : Turnover rate of active pool
    stt : Temperature scalar
    sww : Water scalar
    """
    stt = st(t)
    sww = sut(s, sfc)    
    Ftex = f_tex(c1, c2, CS_Fr)
    
    Fa = ACTIVE * ka * stt * sww * Ftex
    return Fa

@njit(cache=True)
def f_SLOW(ks, t, SLOW, s, sfc):    
    """
    Fs: Slow pool decomposition flux
    SLOW : Slow pool
    ks : Turnover rate of slow pool
    stt : Temperature scalar
    sww : Water scalar
    """
    stt = st(t)
    sww = sut(s, sfc)
    
    Fs = SLOW * ks * stt * sww
    return Fs

@njit(cache=True)
def f_PASSIVE(kp, t, PASSIVE, s, sfc):    
    """
    Fp: Passive pool decomposition flux
    PASSIVE : Passive pool
    kp : Turnover rate of passive pool
    stt : Temperature scalar
    sww : Water scalar
    """ 
    stt = st(t)
    sww = sut(s, sfc)
    
    Fp = PASSIVE * kp * stt * sww   
    return Fp

@njit(cache=True)
def _hour(state, rain, npp, tf, rates, fixed):
    s, sl, ml, a, slow, passive, npp_c, rsd, db, dbp = state
    t, sfc, sh, sw, sstar, emax, ew, zr, kstex, phi, dbm, sand, texture = fixed
    kls, klm, ka, ks, kp = rates
    dt = 1 / 24
    # Texture-only hydraulics, as in the master.
    swc = phi * zr
    s += rain / swc
    q = 0.0
    if s > 1:
        q = (s - 1) * swc
        s = 1.0
    i_rate = (rain - q) * 1000 * dt
    et = evapotranspiration(s, sh, sw, sstar, emax, ew) * dt
    lk = leakage_carbon(s, sh, phi, phi, kstex, 0.286, 0., 1.5) * dt
    s -= (et + lk) / swc
    soc = (((a/100 + slow/100 + passive/100)*10)/(db*30))/10
    db = 100 / (soc*(1.724/0.244)+(100-soc*1.724)/dbm) if 0 <= soc < 5.8 else 0.244
    dbp = bulkdensityplow(db, i_rate, rain, tf, dbp, sand)
    # Surface residue and annual harvest.
    npp_c += npp * dt
    fi = wbmx = f = mixed = 0.0
    x3v = x3(s, sfc, tf)
    if tf == 1 or tf == 3:
        rsd += (1-0.45)*npp_c
        npp_c = 0.0
    if tf == 1:
        mixed = rsd*(1-np.exp(-56.9*0.3*0.5))
        rsd -= mixed
    elif tf == 2 or tf == 3 or tf == 4:
        f = rsd/(rsd+np.exp(4.59-0.00713*rsd))
        wbmx = cs(t, db, dbp, 4 if tf == 2 else tf, sfc, 0.3, s)*x3v*f
        fi = wbmx*rsd
        rsd -= fi*dt
    # All balances use the same pre-update carbon pools.
    csv = cs(t, db, dbp, tf, sfc, 0.3, s)
    fls = f_StrLitter(sl, kls, t, 0.3, s, sfc)
    flm = f_MetLitter(ml, klm, t, s, sfc)
    fa = f_ACTIVE(ka, t, a, 0.85, 0.68, texture, s, sfc)
    fs = f_SLOW(ks, t, slow, s, sfc)
    fp = f_PASSIVE(kp, t, passive, s, sfc)
    if tf == 1 or tf == 2:
        fls, flm, fa, fs, fp = fls*csv, flm*csv, fa*csv, fs*csv, fp*csv
    sl += (0.66*fi-fls)*dt
    ml += ((1-0.66)*fi-flm)*dt
    if tf == 1:
        sl += mixed*0.87
        ml += mixed*0.13
    a += ((1-0.3)*0.5*fls+fs*0.42+flm*0.45+fp*0.45-fa)*dt
    slow += (0.3*0.7*fls+fa-(fa*(f_tex(0.85,0.68,texture)+0.004)+fs))*dt
    passive += (fa*0.004+fs*0.03-fp)*dt
    return (s,sl,ml,a,slow,passive,npp_c,rsd,fi,fa,fs,fp,fls,flm,npp,csv,float(ox(0.3,tf)),float(x1(db,dbp,tf)),db,dbp,wbmx,float(x3v),f)

@njit(cache=True)
def _run(state, rain, npp, rates, fixed, ct_years, nt_years):
    annual = np.zeros((ct_years+nt_years,23))
    for i in range((ct_years+nt_years)*HOURS):
        tf = (0 if i < HOURS else (1 if i % HOURS == 0 else 2)) if i <= ct_years*HOURS else (3 if i % HOURS == 0 else 4)
        row = _hour(state,rain[i%len(rain)],npp[i%len(npp)],tf,rates,fixed)
        for j in range(23):
            if not np.isfinite(row[j]):
                raise ValueError('Nonfinite hourly output')
            annual[i//HOURS,j] += row[j]
        for j in range(8):
            state[j]=row[j]
        state[8],state[9]=row[18],row[19]
        if state[0]<0 or state[0]>1 or np.any(state[1:8]<0):
            raise ValueError('Invalid hourly moisture or carbon stock')
    return annual/HOURS

def load_rates(path='settings-constrained.json'):
    shared=json.loads(Path(path).read_text())['shared']
    expected=dict(z5=.3,pli=.66,LigFrac=.3,c1=.85,c2=.68,plsa=.5,psa=.42,plma=.45,ppa=.45,plss=.7,pap=.004,psp=.03)
    for k,v in expected.items():
        if not np.isclose(shared[k],v):
            raise ValueError(f'Calibration/master mismatch: {k}')
    return np.array([shared[k] for k in RATE_NAMES],dtype=float)

def site_arrays(site):
    p=SITES[site]
    fixed=np.array([p[k] for k in ('t','sfc','sh','sw','sstar','emax','ew','zr','kstex','phitex','dbm','SAN','CS_Fr')],dtype=float)
    state=np.array([.5,50,20,p['ACTIVE0'],p['SLOW0'],p['PASSIVE0'],0,0,p['db0'],.78],dtype=float)
    return state,fixed

def run_site(site,rain,npp,rates,ct_years=3000,nt_years=30):
    """Return annual means, repeating forcing blocks without allocating long arrays."""
    rain,npp,rates=(np.asarray(x,dtype=float) for x in (rain,npp,rates))
    if any(x.ndim!=1 or len(x)==0 or not np.all(np.isfinite(x)) or np.any(x<0) for x in (rain,npp,rates)):
        raise ValueError('Invalid forcing or rates')
    if len(rates)!=5 or np.any(rates<=0) or ct_years<1 or nt_years<1 or len(rain)%HOURS or len(npp)%HOURS:
        raise ValueError('Expected positive rates, whole-year forcing blocks and positive CT/NT durations')
    state,fixed=site_arrays(site)
    annual=_run(state,rain,npp,rates,fixed,ct_years,nt_years)
    df=pd.DataFrame(annual,columns=COLUMNS,index=pd.RangeIndex(1,len(annual)+1,name='Years'))
    df['RSD_surface']=df['RSD']
    df['SOC']=df[['ACTIVE','SLOW','PASSIVE']].sum(axis=1)
    return df
