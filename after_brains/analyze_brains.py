"""
analyze_brains.py -- after BRAINS: the black-hole mass and H-beta lag from BRAINS, next to the CCF ones,
with checks that tell you whether the results look trustworthy.

Written Dec 2026 for the BRAINS pipeline (replaces Aidan's view_mass_dist.py / check_model_params.py,
now in old_code/).

What it reads
  BRAINS run folder   the folder you ran BRAINS in, copied back from the cluster: param_line2d and
                      data/ with posterior_sample_2d.txt, para_names_2d.txt, tran2d_rec.txt, the H-beta
                      line file, and (if there) pline2d_data.txt
  CCF folder          ccf_lags.py's results for the season: ccf_whole_line_<m#>.txt (+ _centroids.txt)
                      and, if you ran them, velocity_lags_<scheme>_<m#>.txt

What it works out
  BRAINS   (any BLR model 1-9, old or new BRAINS parameter names)
           black-hole mass  = exp(ln Mbh) x 10^6 Msun, for every posterior sample
           mean lag         = centroid of the transfer function, sum(tau Psi) / sum(Psi), Psi summed over
                              velocity; per velocity column too (lag vs velocity)
           R_BLR            = exp(ln Rblr), the mean BLR radius (light days); models 3 and 4 have only
                              an inner radius, exp(ln Rin), reported as R_in
           inclination, opening angle
  CCF      lag              = whole-line CCF centroid / (1 + z)   (BRAINS works in the REST frame: it
                              divides the input times by 1 + z, so the CCF lag is converted to match)
           line widths      = sigma_line and FWHM of the RMS H-beta profile of the same nights BRAINS fit,
                              with a pixel bootstrap (measure_linewidth.py, Peterson et al. 2004 / MAHA),
                              minus the instrumental width in quadrature (FWHM 925 km/s; for sigma_line
                              925 / 2.355)
           virial product   VP = c tau V^2 / G, every lag draw paired with every width draw
           mass             M = f VP,  f_sigma = 4.47,  f_FWHM = 1.12  (RMS profile; Woo et al. 2015)
  Both     implied f = M_BRAINS / VP (what f BRAINS says this AGN has)
  Errors are the 15.87 / 84.13 percentiles around the median (68%).

Checks (GOOD / CHECK / BAD, each with an explanation in the window and the report)
  enough posterior samples; model fits the data (chi^2 per point); mass / BLR parameters not piled up
  at the edge of their prior; CCF peak r, lag significance, lag not at the edge of the lag range;
  BRAINS vs CCF lag; implied f vs the usual f.

Yan-Rong Li's own BRAINS plots (results_2d.pdf, tran2d.pdf, hist.pdf, cdnest.pdf, clouds, ...) are made
with his bbackend package, unchanged, in <output>/yanrong_plots/. bbackend needs an absolute FileDir in
the param file, so a copy of param_line2d with one is written there; the run folder is not touched.

Usage (from software/):
  python after_brains/analyze_brains.py          <- setup window (settings remembered per object)
  python after_brains/analyze_brains.py <brains_run_dir, e.g. ../TON1187/brains_input/season2/model6> <output_dir> --ccf <ccf season folder> -em m0
        [--season season2] [--lsf 925] [--nboot 500] [--no-yanrong] [--no-window]

Writes, in <output folder>/<season>/model<N>/ (one BLR model per run of this script):
  after_brains_<season>_model<N>_<m#>.txt         the report: every number and every check, explained
  after_brains_<season>_model<N>_<m#>_<plot>.png  the viewer's plots (lag, mass, velocity, fit, widths, parameters)
  yanrong_plots/                         Yan-Rong's plots and their log
"""

import os
import re
import sys
import shutil
import argparse
import subprocess
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'backend_code'))  # helpers live in software/backend_code/
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
import setup_window as sw
import measure_linewidth as mlw

sw.style_plots()

C_KMS = 299792.458
C_CMS = 2.99792458e10
G_CGS = 6.674e-8
MSUN = 1.989e33
DAY = 86400.0
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))     # 2.355: Gaussian FWHM / sigma
F_SIGMA, F_FWHM = 4.47, 1.12                           # Woo et al. 2015, RMS sigma_line and RMS FWHM
LOG_F_SCATTER = 0.4                                    # dex: how far single AGN usually sit from the mean f
PERC = (15.87, 50.0, 84.13)
_trapz = getattr(np, 'trapezoid', None) or np.trapz

COLORS = {'brains': '#0072B2', 'ccf': '#D55E00', 'ccf2': '#009E73', 'grey': '#777777'}
STATUS_COLORS = {'GOOD': '#1a7f37', 'CHECK': '#b35900', 'BAD': '#c62828', 'INFO': '#555555'}


# ================================================================ small helpers

def summary(x):
    """(median, minus, plus) with the 68% interval, ignoring nan."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    lo, mid, hi = np.percentile(x, PERC)
    return mid, mid - lo, hi - mid


def fmt(s, digits=2):
    mid, lo, hi = s
    if not np.isfinite(mid):
        return '--'
    return f'{mid:.{digits}f} -{lo:.{digits}f} +{hi:.{digits}f}'


def read_param_file(path):
    """BRAINS param file ('Key  value  % comment') into {key: value string}."""
    out = {}
    with open(path) as fh:
        for line in fh:
            line = line.split('%')[0].strip()
            if line and not line.startswith('#'):
                parts = line.split(None, 1)
                out[parts[0]] = parts[1].strip() if len(parts) > 1 else ''
    return out


def read_line2d(path):
    """A BRAINS 2d line file ('# nt nv', then per night '# time' and nv rows) -> times, array[nt, nv, ncol]."""
    with open(path) as fh:
        nt, nv = (int(x) for x in fh.readline().lstrip('#').split()[:2])
        times, rows = [], []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('#'):
                times.append(float(line[1:]))
            else:
                rows.append([float(x) for x in line.split()])
    return np.array(times), np.array(rows).reshape(nt, nv, -1)


def read_para_names(path):
    """para_names_2d.txt -> list of dicts (name, lo, hi, fixed)."""
    names = np.genfromtxt(path, comments='#', dtype=[int, 'U30', float, float, int, int, float],
                          delimiter=[4, 30, 12, 12, 4, 5, 15], autostrip=True)
    # the column-header line starts with spaces before its '#', so it comes back as an empty row: skip it
    return [{'name': str(n[1]), 'lo': n[2], 'hi': n[3], 'fixed': n[5] == 1} for n in np.atleast_1d(names) if str(n[1])]


def run_temperature(run_dir):
    """The posterior temperature from post_process_start (or brains_start); 1 if none is found.

    Reads 'TEMPERATURE=20' (the current job scripts) or a '-pt20' / '-t20' option on the brains command line
    (older scripts).
    """
    for name in ('post_process_start', 'brains_start.sh', 'brains_start'):
        path = os.path.join(run_dir, name)
        if not os.path.isfile(path):
            continue
        text = open(path).read()
        m = (re.search(r'^\s*TEMPERATURE=([\d.]+)', text, re.M) or
             re.search(r'^\s*(?:srun|mpiexec|mpirun)?.*?brains\S*\s+\S+\s+-[a-z]*t\s*([\d.]+)', text, re.M | re.I))
        if m:
            return float(m.group(1)), name
    return 1.0, None


# ================================================================ BRAINS

def count_rows(path):
    """Number of data lines (not '#') in a text file, read in blocks (no big memory)."""
    n = 0
    with open(path) as fh:
        for line in fh:
            if line.strip() and not line.startswith('#'):
                n += 1
    return n


def transfer_function_lags(path, ns, ntau, chunk_samples=50):
    """Mean lag per posterior sample and mean lag per velocity column, from tran2d_rec.txt.

    The file is ns blocks of ntau rows (column 0 = lag, the rest = velocity columns); it is a few hundred MB,
    so it is read chunk_samples blocks at a time instead of all at once.
    BRAINS bins the clouds' lags into ntau equal bins (tau = bin centers), so the mean is a plain weighted sum.
    """
    rows = count_rows(path)
    if not ntau or rows != ns * ntau:
        ntau = rows // ns
    mean_lag, lag_v = np.empty(ns), None
    reader = pd.read_csv(path, sep=r'\s+', header=None, comment='#', chunksize=chunk_samples * ntau, dtype=np.float64)
    start = 0
    for block in reader:
        tr = block.to_numpy().reshape(-1, ntau, block.shape[1])
        tau, psi = tr[:, :, 0], tr[:, :, 1:]
        if lag_v is None:
            lag_v = np.empty((ns, psi.shape[2]))
        k = tr.shape[0]
        with np.errstate(invalid='ignore', divide='ignore'):
            psi_tau = psi.sum(axis=2)
            mean_lag[start:start + k] = (tau * psi_tau).sum(axis=1) / psi_tau.sum(axis=1)
            lag_v[start:start + k] = (tau[:, :, None] * psi).sum(axis=1) / psi.sum(axis=1)
        start += k
    return mean_lag, lag_v


def find_param(index, *patterns):
    """Index of the first parameter whose name matches one of the regex patterns (None if none does).

    Names differ between BRAINS versions and models: 0.1.9 (ARCC brains/20240307) writes BLR_model_ln(Mbh)
    and BLR_model_Inc, newer versions BLR_model_ln(Mbh/1e6) and BLR_model_cos(Inc); models 3 and 4 have
    an inner radius ln(Rin) instead of the mean radius ln(Rblr).
    """
    for pat in patterns:
        for name, i in index.items():
            if re.fullmatch(pat, name):
                return i
    return None


def load_brains(run_dir):
    param = read_param_file(os.path.join(run_dir, 'param_line2d'))
    data = os.path.join(run_dir, 'data')
    z = float(param['Redshift'])
    names = read_para_names(os.path.join(data, 'para_names_2d.txt'))
    sample = np.loadtxt(os.path.join(data, 'posterior_sample_2d.txt'), ndmin=2)
    ns = sample.shape[0]
    index = {p['name']: i for i, p in enumerate(names)}

    mean_lag, lag_v = transfer_function_lags(os.path.join(data, 'tran2d_rec.txt'), ns, int(float(param.get('NTau', 0))))

    line_file = os.path.join(run_dir, param['Line2DFile'])
    times, prof = read_line2d(line_file)
    em = re.search(r'_(m\d)$', param['Line2DFile'])
    i_mass = find_param(index, r'BLR_model_ln\(Mbh.*\)')
    if i_mass is None:
        sys.exit('No black-hole mass parameter (BLR_model_ln(Mbh...)) in data/para_names_2d.txt')
    i_rad = find_param(index, r'BLR_model_ln\(Rblr\)', r'BLR_model_ln\(Rin\)')
    out = {'param': param, 'z': z, 'names': names, 'index': index, 'sample': sample, 'ns': ns,
           'blr_model': param.get('FlagBLRModel', '?'),
           'mass': np.exp(sample[:, i_mass]) * 1e6, 'mass_name': names[i_mass]['name'].replace('BLR_model_', ''),
           'mean_lag': mean_lag, 'lag_v': lag_v,
           'times': times, 'wave_obs': prof[0, :, 0], 'flux': prof[:, :, 1], 'err': prof[:, :, 2],
           'line_file': line_file, 'em': em.group(1) if em else '', 'model': None,
           'line_center': float(param.get('LineCenter', 4861.0))}
    if i_rad is not None:
        out['rblr'] = np.exp(sample[:, i_rad])
        out['radius_label'] = ('R_BLR, mean radius (light days)' if 'Rblr' in names[i_rad]['name']
                               else 'R_in, inner BLR radius (light days)')
    i_inc = find_param(index, r'BLR_model_Inc', r'BLR_model_cos\(Inc\)')      # cos(inclination) in both versions
    if i_inc is not None:
        out['inc'] = np.degrees(np.arccos(np.clip(sample[:, i_inc], -1, 1)))
    i_opn = find_param(index, r'BLR_model_Opn')
    if i_opn is not None:
        out['opn'] = sample[:, i_opn]
    model_file = os.path.join(data, 'pline2d_data.txt')
    if os.path.isfile(model_file):
        _, mod = read_line2d(model_file)
        if mod.shape[:2] == prof.shape[:2]:
            out['model'] = mod[:, :, 1]
    out['temperature'], out['temperature_from'] = run_temperature(run_dir)
    return out


# ================================================================ CCF

def load_ccf(ccf_dir, em, z, rng):
    """Whole-line CCF summary + centroid distribution (rest frame), and velocity-resolved lags if present."""
    path = os.path.join(ccf_dir, f'ccf_whole_line_{em}.txt')
    if not os.path.isfile(path):
        return None
    out = {'file': path, 'lag_range': (np.nan, np.nan)}
    with open(path) as fh:
        for line in fh:
            m = re.search(r'lag range \[([-\d.]+), ([-\d.]+)\]', line)
            if m:
                out['lag_range'] = (float(m.group(1)), float(m.group(2)))
            parts = line.split()
            if parts and parts[0] in ('centroid', 'peak'):
                out[parts[0]] = tuple(float(x) for x in parts[1:4])     # value, minus, plus (observed frame)
            elif parts and parts[0] == 'max_r':
                out['max_r'] = float(parts[1])
    dist = os.path.join(ccf_dir, f'ccf_whole_line_{em}_centroids.txt')
    if os.path.isfile(dist):
        obs = np.loadtxt(dist, ndmin=1)
        out['dist_note'] = f'{obs.size} Monte Carlo centroids from {os.path.basename(dist)}'
    else:   # older ccf_lags.py runs saved only the summary: draw from a two-sided normal around it
        mid, lo, hi = out['centroid']
        side = rng.random(5000) < lo / (lo + hi)
        obs = mid - np.abs(rng.normal(0, lo, 5000)) * side + np.abs(rng.normal(0, hi, 5000)) * ~side
        out['dist_note'] = ('drawn from the centroid +/- errors (rerun ccf_lags.py to save the real Monte Carlo '
                            'centroids in ccf_whole_line_<m#>_centroids.txt)')
    out['lag_obs'] = obs
    out['lag_rest'] = obs / (1 + z)
    out['velocity'] = {}
    for scheme in ('eqwidth', 'eqflux'):
        vpath = os.path.join(ccf_dir, f'velocity_lags_{scheme}_{em}.txt')
        if not os.path.isfile(vpath):
            continue
        rows, v0 = [], None
        with open(vpath) as fh:
            for line in fh:
                if line.startswith('#'):
                    m = re.search(r'v0 ([\d.]+) A', line)
                    v0 = float(m.group(1)) if m else v0
                    continue
                p = line.split()
                rows.append([float(x) for x in p[3:10]] + [p[10] if len(p) > 10 else ''])
        out['velocity'][scheme] = {'v_lo': np.array([r[0] for r in rows]), 'v_hi': np.array([r[1] for r in rows]),
                                   'v_cen': np.array([r[2] for r in rows]),
                                   'lag': np.array([r[3] for r in rows]) / (1 + z),
                                   'lo': np.array([r[4] for r in rows]) / (1 + z),
                                   'hi': np.array([r[5] for r in rows]) / (1 + z),
                                   'status': [r[7] for r in rows], 'v0': v0}
    return out


# ================================================================ line widths and virial masses

def line_widths(b, lsf, nboot):
    """sigma_line and FWHM of the RMS profile of the nights BRAINS fit (rest frame), bootstrapped, LSF removed."""
    wave = b['wave_obs'] / (1 + b['z'])
    rms = np.std(b['flux'], axis=0, ddof=1)
    p = {'line_win': (wave[0], wave[-1]), 'split': None}          # no continuum windows: the profile is line only
    direct = mlw.measure_widths(wave, rms, p)
    boot = mlw.bootstrap(wave, rms, p, nboot, seed=42)
    lsf_sig = lsf / FWHM_PER_SIGMA
    with np.errstate(invalid='ignore'):
        fwhm = np.sqrt(boot['samp_fwhm_kms'] ** 2 - lsf ** 2)
        sigma = np.sqrt(boot['samp_sigma_kms'] ** 2 - lsf_sig ** 2)
    return {'wave': wave, 'rms': rms, 'mean': b['flux'].mean(axis=0), 'direct': direct, 'nok': boot['nok'],
            'nfail': boot['nfail'], 'fwhm': fwhm[np.isfinite(fwhm)], 'sigma': sigma[np.isfinite(sigma)],
            'fwhm_obs': boot['samp_fwhm_kms'], 'sigma_obs': boot['samp_sigma_kms'], 'lsf': lsf, 'lsf_sig': lsf_sig}


def virial_product(lag_rest, width_kms):
    """c tau V^2 / G in Msun, every lag paired with every width."""
    return (C_CMS * DAY * lag_rest[:, None] * (width_kms[None, :] * 1e5) ** 2 / G_CGS / MSUN).ravel()


def implied_log_f(mass, vp, rng, n=20000):
    vp = vp[vp > 0]
    if vp.size == 0:
        return np.array([np.nan])
    return np.log10(rng.choice(mass, n) / rng.choice(vp, n))


# ================================================================ checks

def check(status, name, value, why):
    return {'status': status, 'name': name, 'value': value, 'why': why}


def prior_edges(b):
    """Free BLR parameters with > 20% of the samples in the outer 5% of the prior at one end; unconstrained mass."""
    piled, unconstrained = [], []
    for i, p in enumerate(b['names']):
        if not p['name'].startswith('BLR_model_') or p['fixed'] or i >= b['sample'].shape[1]:
            continue
        x = b['sample'][:, i]
        width = p['hi'] - p['lo']
        lo_frac = np.mean(x < p['lo'] + 0.05 * width)
        hi_frac = np.mean(x > p['hi'] - 0.05 * width)
        if max(lo_frac, hi_frac) > 0.2:
            piled.append((p['name'].replace('BLR_model_', ''), 'low' if lo_frac > hi_frac else 'high',
                          max(lo_frac, hi_frac)))
        q16, q84 = np.percentile(x, (15.87, 84.13))
        if (q84 - q16) > 0.5 * width:
            unconstrained.append(p['name'].replace('BLR_model_', ''))
    return piled, unconstrained


def make_checks(b, c, res):
    out = []
    # ---- BRAINS sampling
    ns = b['ns']
    st = 'GOOD' if ns >= 500 else 'CHECK' if ns >= 100 else 'BAD'
    out.append(check(st, 'BRAINS: posterior samples', f'{ns}',
        'How many independent posterior samples BRAINS kept. Every BRAINS number here is a median and 68% '
        'interval of these samples, so with too few the errors (and even the medians) are noisy.\n'
        'GOOD >= 500, CHECK 100-500, BAD < 100.\n'
        'Fix: let DNest run longer (MaxNumberSaves in param/OPTIONS2D) or check that the post-processing '
        'temperature (-t in post_process_start) is not too low.'))
    t = b['temperature']
    out.append(check('INFO', 'BRAINS: temperature', f'T = {t:g}' + (f' (from {b["temperature_from"]})' if b['temperature_from'] else ' (none found)'),
        'BRAINS divides the log-likelihood by the temperature T when it makes the posterior. T > 1 widens the '
        'posterior; it is used when the model cannot fit the data within the error bars (errors too small, '
        'or a BLR model that is too simple), so that the quoted errors are not unrealistically small.\n'
        'Compare it with the chi^2 per data point below: if chi^2/N is much larger than T, the errors are '
        'probably still too small; if T is much larger than chi^2/N, the errors may be inflated.\n'
        'Yan-Rong\'s cdnest.pdf (yanrong_plots/) is drawn with this T. In its bottom panel (posterior weights '
        'vs log X) the peak should be well inside the plot; a peak squashed against the right-hand edge means '
        'DNest stopped too early (more saves in OPTIONS2D, or a smaller PTol).'))
    if b['model'] is not None:
        chi = ((b['flux'] - b['model']) / b['err']) ** 2
        chi_n = chi.mean()
        res['chi2_epoch'] = chi.mean(axis=1)
        st = 'GOOD' if chi_n <= 1.5 else 'CHECK' if chi_n <= 3 else 'BAD'
        out.append(check(st, 'BRAINS: fit to the data', f'chi^2/N = {chi_n:.2f}',
            'Mean of ((data - model) / error)^2 over every pixel of every night, with the model BRAINS saved in '
            'data/pline2d_data.txt. About 1 means the model fits as well as the error bars allow.\n'
            'GOOD <= 1.5, CHECK 1.5-3, BAD > 3.\n'
            'Much larger than 1: the model misses real structure or the errors are too small (try a larger-error '
            'method such as m1/m4, or a higher temperature). Much smaller than 1: the errors are too big.\n'
            'See the "Fit" tab: the nights with the largest chi^2 are where to look.'))
    else:
        out.append(check('INFO', 'BRAINS: fit to the data', 'no data/pline2d_data.txt',
                         'data/pline2d_data.txt (the model at the data points) was not found, so the fit was not checked.'))
    piled, unconstrained = prior_edges(b)
    mname = b['mass_name']
    mass_piled = [p for p in piled if p[0] == mname]
    if mass_piled:
        out.append(check('BAD', 'BRAINS: mass at its prior edge', f'{mass_piled[0][2]:.0%} at the {mass_piled[0][1]} end',
            f'More than 20% of the {mname} samples are in the outer 5% of its prior range. The mass is then set by '
            f'the prior, not the data, and is not a measurement. Check the {mname} limits in data/para_names_2d.txt '
            'and the BLR model; widening the prior and rerunning is the usual fix.'))
    else:
        mid = np.log10(summary(b['mass'])[0])
        out.append(check('GOOD', 'BRAINS: mass away from prior edges', f'log M = {mid:.2f}',
            f'Fewer than 20% of the {mname} samples are in the outer 5% of its prior, so the mass is not being '
            'held up by the prior limits. (See the "Parameters" tab: x-axes are the full prior range.)'))
    if mname in unconstrained:
        out.append(check('BAD', 'BRAINS: mass constrained?', 'posterior covers > half the prior',
            f'The 68% interval of {mname} spans more than half of its prior range: the data barely constrain the '
            'mass. Do not quote it as a measurement.'))
    others = [p for p in piled if p[0] != mname]
    out.append(check('CHECK' if others else 'GOOD', 'BRAINS: other BLR parameters',
        ', '.join(f'{n} ({e})' for n, e, _ in others) if others else 'none at a prior edge',
        'BLR parameters with more than 20% of their samples in the outer 5% of the prior range at one end. '
        'Some are physically allowed to sit at an edge (e.g. xi = 0 or fellip = 0), but an edge often means '
        'the prior is too narrow or the model is struggling. Look at them in the "Parameters" tab and in '
        'Yan-Rong\'s hist.pdf.\nParameters whose 68% interval covers more than half the prior (not constrained '
        f'by the data): {", ".join(unconstrained) if unconstrained else "none"}.'))

    if c is None:
        out.append(check('INFO', 'CCF', 'no CCF results found',
                         'ccf_whole_line_<m#>.txt was not found, so nothing was compared. Run ccf_lags.py first.'))
        return out
    # ---- CCF quality
    r = c.get('max_r', np.nan)
    st = 'BAD' if not np.isfinite(r) or r < 0.5 else 'CHECK' if r < 0.8 else 'GOOD'
    out.append(check(st, 'CCF: peak correlation r', 'no clear peak' if not np.isfinite(r) else f'{r:.2f}',
        'How well the shifted continuum matches the H-beta light curve at the best lag (1 = perfect).\n'
        'GOOD >= 0.8, CHECK 0.5-0.8, BAD < 0.5 or no peak. A weak peak means the lag (and the CCF mass) is '
        'poorly defined; usually too little variability or too few nights.'))
    mid, lo, hi = c['centroid']
    sig = mid / lo if lo > 0 else np.inf
    st = 'GOOD' if sig >= 3 else 'CHECK' if sig >= 2 else 'BAD'
    out.append(check(st, 'CCF: lag significance', f'centroid / error = {sig:.1f}',
        'The CCF centroid lag divided by its lower error: how many sigma the lag is above zero.\n'
        'GOOD >= 3, CHECK 2-3, BAD < 2 (the lag is consistent with zero; no mass from it).'))
    l1, l2 = c['lag_range']
    edge = 0.1 * (l2 - l1)
    st = 'BAD' if (mid - l1 < edge or l2 - mid < edge) else 'GOOD'
    out.append(check(st, 'CCF: lag inside the search range', f'{mid:.1f} d in [{l1:g}, {l2:g}] (observed)',
        'The CCF only searches lags in this range. A centroid within 10% of either end is probably cut off by '
        'the range: widen lag_lo / lag_hi in ccf_lags.py and rerun.'))

    # ---- BRAINS vs CCF
    bl, cl = summary(b['mean_lag']), summary(c['lag_rest'])
    if bl[0] > cl[0]:
        comb = np.hypot(bl[1], cl[2])
    else:
        comb = np.hypot(bl[2], cl[1])
    n = abs(bl[0] - cl[0]) / comb if comb > 0 else np.inf
    st = 'GOOD' if n <= 1 else 'CHECK' if n <= 2 else 'BAD'
    out.append(check(st, 'BRAINS vs CCF lag', f'{bl[0]:.1f} vs {cl[0]:.1f} d: {n:.1f} sigma apart',
        'BRAINS\' mean lag (centroid of its transfer function) against the CCF centroid lag, both in the rest '
        'frame. They measure similar things, so they should agree within about 1-2 sigma (errors combined on the '
        'sides facing each other).\nGOOD <= 1 sigma, CHECK 1-2, BAD > 2.\n'
        'A big difference: check the CCF first (peak r, range), then the BRAINS fit. They are not expected to '
        'be identical: the CCF depends on the continuum\'s own variability timescale, BRAINS does not.'))
    for key, label, f in (('sigma', 'sigma_line', F_SIGMA), ('fwhm', 'FWHM', F_FWHM)):
        lf = summary(res[f'logf_{key}'])
        d = abs(lf[0] - np.log10(f))
        st = 'GOOD' if d <= LOG_F_SCATTER else 'CHECK' if d <= 2 * LOG_F_SCATTER else 'BAD'
        out.append(check(st, f'Implied f ({label})', f'log f = {lf[0]:.2f} (usual {np.log10(f):.2f})',
            f'f = M_BRAINS / VP, the virial factor BRAINS implies for this AGN, with VP = c tau V^2 / G from the '
            f'CCF lag and the RMS {label}. Woo et al. (2015) found an average f = {f} (log {np.log10(f):.2f}) for '
            f'RMS {label} masses; single AGN with dynamical-modeling masses scatter around the average by about '
            f'0.3-0.4 dex (Pancoast et al. 2014; Williams et al. 2018).\n'
            f'GOOD within {LOG_F_SCATTER} dex, CHECK within {2 * LOG_F_SCATTER}, BAD beyond. '
            'BAD means the BRAINS and CCF masses really disagree; check the lags and the line widths.'))
    return out


# ================================================================ plots

def plot_lag(fig, b, c):
    ax = fig.add_subplot(111)
    bl = summary(b['mean_lag'])
    allx = [b['mean_lag']] + ([c['lag_rest']] if c else [])
    lo, hi = np.nanpercentile(np.concatenate(allx), (0.5, 99.5))
    bins = np.linspace(lo, hi, 60)
    ax.hist(b['mean_lag'], bins, density=True, color=COLORS['brains'], alpha=0.55,
            label=f'BRAINS mean lag  {fmt(bl, 1)} d')
    ax.axvline(bl[0], color=COLORS['brains'], lw=2)
    if c:
        cl = summary(c['lag_rest'])
        ax.hist(c['lag_rest'], bins, density=True, color=COLORS['ccf'], alpha=0.45,
                label=f'CCF centroid / (1+z)  {fmt(cl, 1)} d')
        ax.axvline(cl[0], color=COLORS['ccf'], lw=2)
    ax.set_xlabel('H-beta lag, rest frame (days)')
    ax.set_ylabel('probability density')
    ax.set_title('Time lag: BRAINS vs CCF (both rest frame)')
    ax.legend(loc='upper right')


def plot_mass(fig, b, res):
    ax = fig.add_subplot(111)
    sets = [('BRAINS', np.log10(b['mass']), COLORS['brains'])]
    if 'mass_sigma' in res:
        sets += [(f'CCF, RMS sigma_line, f = {F_SIGMA}', np.log10(res['mass_sigma'][res['mass_sigma'] > 0]), COLORS['ccf']),
                 (f'CCF, RMS FWHM, f = {F_FWHM}', np.log10(res['mass_fwhm'][res['mass_fwhm'] > 0]), COLORS['ccf2'])]
    lo, hi = np.nanpercentile(np.concatenate([s[1] for s in sets]), (0.5, 99.5))
    bins = np.linspace(lo, hi, 60)
    for label, x, col in sets:
        s = summary(x)
        ax.hist(x, bins, density=True, histtype='stepfilled' if label == 'BRAINS' else 'step',
                color=col, alpha=0.5 if label == 'BRAINS' else 1, lw=2, label=f'{label}:  log M = {fmt(s)}')
        ax.axvline(s[0], color=col, lw=1.5, ls='-' if label == 'BRAINS' else '--')
    ax.set_xlabel(r'log$_{10}$ ($M_{\rm BH}$ / $M_\odot$)')
    ax.set_ylabel('probability density')
    ax.set_title('Black-hole mass')
    ax.legend(loc='upper left', fontsize=sw.FONT_SIZE - 3)


def plot_velocity(fig, b, c, w):
    v0 = next((s['v0'] for s in (c or {}).get('velocity', {}).values() if s['v0']), None) or b['line_center']
    vel = C_KMS * (w['wave'] - v0) / v0
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': (1, 2)})
    ax1.plot(vel, w['rms'], color='k', label='RMS')
    ax1.plot(vel, w['mean'] * w['rms'].max() / w['mean'].max(), color=COLORS['grey'], lw=1, label='mean (scaled)')
    ax1.set_ylabel('flux')
    ax1.legend(fontsize=sw.FONT_SIZE - 3)
    ax1.set_title(f'Lag vs velocity (zero velocity at {v0:.2f} A rest)')
    # BRAINS: velocity grid of the reconstructed transfer function spans the data range (as Yan-Rong's plot_tran2d)
    nv = b['lag_v'].shape[1]
    vb = C_KMS * (np.linspace(b['wave_obs'][0], b['wave_obs'][-1], nv) / (1 + b['z']) - v0) / v0
    q = np.nanpercentile(b['lag_v'], PERC, axis=0)
    ax2.fill_between(vb, q[0], q[2], color=COLORS['brains'], alpha=0.3, label='BRAINS mean lag per velocity (68%)')
    ax2.plot(vb, q[1], color=COLORS['brains'], lw=2)
    marks = {'eqwidth': ('o', COLORS['ccf']), 'eqflux': ('s', COLORS['ccf2'])}
    for scheme, s in (c or {}).get('velocity', {}).items():
        mk, col = marks[scheme]
        for k in range(len(s['lag'])):
            ok = s['status'][k] == 'OK'
            ax2.errorbar(s['v_cen'][k], s['lag'][k], yerr=[[s['lo'][k]], [s['hi'][k]]],
                         xerr=[[s['v_cen'][k] - s['v_lo'][k]], [s['v_hi'][k] - s['v_cen'][k]]], fmt=mk, color=col,
                         mfc=col if ok else 'white', capsize=2, label=f'CCF bins ({scheme}); open = not OK' if k == 0 else None)
    ax2.axhline(summary(b['mean_lag'])[0], color=COLORS['brains'], ls=':', lw=1)
    ax2.set_xlabel('velocity (km/s)')
    ax2.set_ylabel('lag, rest frame (days)')
    ax2.legend(fontsize=sw.FONT_SIZE - 3)


def plot_fit(fig, b, res):
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': (2, 1)})
    w = b['wave_obs']
    data = _trapz(b['flux'], w, axis=1)
    err = np.sqrt(np.sum((b['err'] * np.gradient(w)) ** 2, axis=1))
    ax1.errorbar(b['times'], data, err, fmt='o', color='k', ms=4, capsize=2, label='data (integrated H-beta)')
    if b['model'] is not None:
        ax1.plot(b['times'], _trapz(b['model'], w, axis=1), 's-', color=COLORS['brains'], ms=4, lw=1,
                 label='BRAINS model (pline2d_data.txt)')
        ax2.bar(b['times'], res['chi2_epoch'], width=np.ptp(b['times']) / len(b['times']) * 0.6, color=COLORS['brains'])
        ax2.axhline(1, color='k', ls=':')
        ax2.set_ylabel('chi^2 / pixel')
    ax1.set_ylabel('integrated flux')
    ax1.set_title('BRAINS model vs data, night by night')
    ax1.legend(fontsize=sw.FONT_SIZE - 3)
    ax2.set_xlabel('JD - 2457000')


def plot_widths(fig, w):
    ax = fig.add_subplot(2, 1, 1)
    d = w['direct']
    ax.plot(w['wave'], w['rms'], color='k', label='RMS profile (line only)')
    ax.axhline(0, color=COLORS['grey'], lw=0.8)
    pk = np.nanmax(d['prof_win'])
    ax.hlines(pk / 2, d['lam_blue'], d['lam_red'], color=COLORS['ccf2'], lw=2, label='FWHM')
    ax.axvline(d['lam0'], color=COLORS['ccf'], ls='--', lw=1)
    ax.axvspan(d['lam0'] - d['sigma_A'], d['lam0'] + d['sigma_A'], color=COLORS['ccf'], alpha=0.15,
               label='centroid +/- sigma_line')
    ax.set_xlabel('rest wavelength (A)')
    ax.set_ylabel('RMS flux')
    ax.set_title(f'RMS H-beta line width ({w["nok"]} bootstraps kept, {w["nfail"]} failed)')
    ax.legend(fontsize=sw.FONT_SIZE - 3)
    for k, (key, label, lsf) in enumerate((('sigma', 'sigma_line', w['lsf_sig']), ('fwhm', 'FWHM', w['lsf']))):
        a = fig.add_subplot(2, 2, 3 + k)
        a.hist(w[key + '_obs'], 40, color=COLORS['grey'], alpha=0.5, label='measured')
        a.hist(w[key], 40, color=COLORS['ccf'] if key == 'sigma' else COLORS['ccf2'], alpha=0.6,
               label=f'minus LSF ({lsf:.0f} km/s)')
        a.set_xlabel(f'{label} (km/s)')
        a.set_title(fmt(summary(w[key]), 0) + ' km/s')
        a.legend(fontsize=sw.FONT_SIZE - 4)
    fig.tight_layout()


def plot_parameters(fig, b):
    free = [(i, p) for i, p in enumerate(b['names']) if p['name'].startswith('BLR_model_') and not p['fixed']
            and i < b['sample'].shape[1]]
    piled = {n for n, _, _ in prior_edges(b)[0]}
    ncol = 4
    nrow = int(np.ceil(len(free) / ncol))
    for k, (i, p) in enumerate(free):
        ax = fig.add_subplot(nrow, ncol, k + 1)
        name = p['name'].replace('BLR_model_', '')
        ax.hist(b['sample'][:, i], 30, range=(p['lo'], p['hi']), color=COLORS['brains'], alpha=0.7)
        for edge in (p['lo'], p['hi'] - 0.05 * (p['hi'] - p['lo'])):
            ax.axvspan(edge, edge + 0.05 * (p['hi'] - p['lo']), color='red', alpha=0.08)
        ax.set_xlim(p['lo'], p['hi'])
        ax.set_yticks([])
        ax.set_title(name, fontsize=sw.FONT_SIZE - 2, color='red' if name in piled else 'k')
        ax.tick_params(labelsize=sw.FONT_SIZE - 4)
    fig.suptitle('BLR parameters (x-axis = whole prior; red title = piled at a prior edge; shaded = outer 5%)')
    fig.tight_layout()


PLOTS = (('lag', 'Lag'), ('mass', 'Mass'), ('velocity', 'Lag vs velocity'), ('fit', 'Fit'),
         ('widths', 'Line widths'), ('parameters', 'Parameters'))


def make_figures(b, c, w, res):
    figs = {}
    for key, _ in PLOTS:
        fig = Figure(figsize=(10, 8))
        if key == 'lag':
            plot_lag(fig, b, c)
        elif key == 'mass':
            plot_mass(fig, b, res)
        elif key == 'velocity':
            plot_velocity(fig, b, c, w)
        elif key == 'fit':
            plot_fit(fig, b, res)
        elif key == 'widths':
            plot_widths(fig, w)
        else:
            fig.set_size_inches(14, 10)
            plot_parameters(fig, b)
        figs[key] = fig
    return figs


# ================================================================ results table + report

def results_table(b, c, w, res):
    """Rows of (quantity, BRAINS, CCF)."""
    rows = [('H-beta lag, rest frame (days)', fmt(summary(b['mean_lag'])), fmt(summary(c['lag_rest'])) if c else '--')]
    if c:
        pk = c['peak']
        rows.append(('CCF peak lag, rest frame (days)', '--',
                     f'{pk[0] / (1 + b["z"]):.2f} -{pk[1] / (1 + b["z"]):.2f} +{pk[2] / (1 + b["z"]):.2f}'))
    if 'rblr' in b:
        rows.append((b['radius_label'], fmt(summary(b['rblr'])), '--'))
    ccf_m = fmt(summary(res['mass_sigma'] / 1e6)) if 'mass_sigma' in res else '--'
    rows.append(('Black-hole mass (10^6 Msun)', fmt(summary(b['mass'] / 1e6)), ccf_m + '  (sigma_line)'))
    if 'mass_fwhm' in res:
        rows.append(('', '', fmt(summary(res['mass_fwhm'] / 1e6)) + '  (FWHM)'))
    lm = lambda x: fmt(summary(np.log10(x[x > 0])))
    rows.append(('log10 M_BH (Msun)', lm(b['mass']),
                 (lm(res['mass_sigma']) + '  (sigma_line)') if 'mass_sigma' in res else '--'))
    if 'mass_fwhm' in res:
        rows.append(('', '', lm(res['mass_fwhm']) + '  (FWHM)'))
        rows.append(('Virial product VP (10^6 Msun)', '--', fmt(summary(res['vp_sigma'] / 1e6)) + '  (sigma_line)'))
        rows.append(('log f implied = log(M_BRAINS / VP)', fmt(summary(res['logf_sigma'])) + '  (sigma_line)',
                     f'usual {np.log10(F_SIGMA):.2f}'))
        rows.append(('', fmt(summary(res['logf_fwhm'])) + '  (FWHM)', f'usual {np.log10(F_FWHM):.2f}'))
    rows.append(('RMS sigma_line, LSF removed (km/s)', '--', fmt(summary(w['sigma']), 0)))
    rows.append(('RMS FWHM, LSF removed (km/s)', '--', fmt(summary(w['fwhm']), 0)))
    if 'inc' in b:
        rows.append(('Inclination (deg, 0 = face-on)', fmt(summary(b['inc']), 1), '--'))
    if 'opn' in b:
        rows.append(('Opening angle (deg)', fmt(summary(b['opn']), 1), '--'))
    rows.append(('Posterior samples / temperature', f'{b["ns"]} / T = {b["temperature"]:g}', '--'))
    if c:
        rows.append(('CCF peak r', '--', 'no clear peak' if not np.isfinite(c['max_r']) else f'{c["max_r"]:.2f}'))
    return rows


def write_report(path, a, b, c, w, rows, checks, yr_note):
    with open(path, 'w') as fh:
        fh.write(f'# analyze_brains.py -- {a.season}\n')
        fh.write(f'# BRAINS run : {a.brains_run_dir}\n#   BLR model {b["blr_model"]}, line file {os.path.basename(b["line_file"])}, z = {b["z"]}, '
                 f'{b["ns"]} posterior samples, temperature {b["temperature"]:g}\n')
        fh.write(f'# CCF       : {c["file"] if c else "none"}\n')
        if c:
            fh.write(f'#   lag distribution: {c["dist_note"]}\n')
        fh.write(f'# line widths: RMS of the {len(b["times"])} nights in the BRAINS line file, {w["nok"]} pixel '
                 f'bootstraps, LSF FWHM {w["lsf"]:g} km/s (sigma {w["lsf_sig"]:.0f} km/s)\n')
        fh.write('# values: median -minus +plus (68%); BRAINS lags and R_BLR are rest frame; CCF lags divided by 1+z\n\n')
        width = max(len(r[0]) for r in rows) + 2
        fh.write(f'{"":{width}}{"BRAINS":34}CCF\n')
        for q, bv, cv in rows:
            fh.write(f'{q:{width}}{bv:34}{cv}\n')
        fh.write('\n# ---------------- checks\n')
        for ch in checks:
            fh.write(f'\n[{ch["status"]}] {ch["name"]}: {ch["value"]}\n')
            for para in ch['why'].split('\n'):
                fh.write('    ' + para + '\n')
        fh.write(f'\n# Yan-Rong\'s plots: {yr_note}\n')


# ================================================================ Yan-Rong's plots (bbackend, unchanged)

YANRONG_MAX_SAMPLES = 300      # bbackend loads every result file whole (2.8 GB for a 1902-sample run): it is given
                               # a copy of the run thinned to this many posterior samples
YANRONG_MEMORY_GB = 2.5        # each bbackend process is stopped (MemoryError) if it asks for more than this
PER_SAMPLE_FILES = ('con_rec.txt', 'line2d_rec.txt', 'tran2d_rec.txt')   # one block per sample, blank line after each

YANRONG_PLOTS = r'''
import sys, resource, matplotlib
matplotlib.use("Agg")
from bbackend import bplotlib
def mem():
    return "%.2f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
param, clouds, run = sys.argv[1], sys.argv[2], sys.argv[3]
bp = bplotlib(param)
print("LOADED, peak memory", mem(), flush=True)

def corner_png():
    """Yan-Rong's plot_blrmodel_para_hist() corner call, unchanged, on ALL posterior samples, saved as PNG:
    his hist.pdf needs > 2.5 GB (matplotlib rasterizes every corner panel into a 37-inch PDF)."""
    import numpy as np, corner
    import matplotlib.pyplot as plt
    matplotlib.rcParams["text.usetex"] = False
    sample = np.loadtxt(run + "/data/posterior_sample_2d.txt", ndmin=2)
    n = bp.num_param_blrmodel_rm
    prange = np.c_[sample.min(axis=0), sample.max(axis=0)]
    d = prange[:, 1] - prange[:, 0]
    prange[:, 0] -= 0.1 * d
    prange[:, 1] += 0.1 * d
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in bp.para_names["name"][:n]]
    fig = corner.corner(sample[:, :n], range=prange[:n, :], smooth=True, smooth1d=True, labels=[x[10:] for x in names])
    fig.savefig("hist.png", dpi=60, bbox_inches="tight")
    plt.close(fig)
steps = [("hist.png (corner plot, all samples)", corner_png),
         ("results_2d.pdf", lambda: bp.plot_results_2d_style2022()),
         ("tran2d.pdf", lambda: bp.plot_tran2d()),
         ("tran1d.pdf", lambda: bp.plot_tran1d()),
         ("drw.pdf", lambda: bp.plot_drw_parameters()),
         ("fig_clouds.jpg", lambda: bp.plot_clouds(fname=clouds)),
         ("fig_clouds_los.jpg", lambda: bp.plot_clouds_los(fname=clouds))]
for name, step in steps:
    try:
        step()
        print("MADE", name, flush=True)
    except Exception as err:
        print("FAILED", name, "--", type(err).__name__, err, flush=True)
    print("   peak memory so far", mem(), flush=True)
'''

# cdnest.pdf: the same function bplotlib.postprocess() calls, run on the FULL run (it reads only small files)
YANRONG_CDNEST = r'''
import sys, matplotlib
matplotlib.use("Agg")
from bbackend import postprocess
fdir, temp = sys.argv[1], float(sys.argv[2])
try:
    postprocess(2, temp=temp, fcut=0.0, fdir=fdir)
    print("MADE cdnest.pdf (temperature %g)" % temp, flush=True)
except Exception as err:
    print("FAILED cdnest.pdf --", type(err).__name__, err, flush=True)
'''


def thin_run(run_dir, thin_dir, nkeep):
    """Copy of the run's data with nkeep posterior samples (evenly spaced + the most probable one), for bbackend.

    Files are streamed line by line, so this needs almost no memory. Returns (kept, total).
    """
    data, tdata = os.path.join(run_dir, 'data'), os.path.join(thin_dir, 'data')
    os.makedirs(tdata, exist_ok=True)
    info = np.loadtxt(os.path.join(data, 'posterior_sample_info_2d.txt'), ndmin=1)
    ns = info.size
    keep = set(np.linspace(0, ns - 1, min(nkeep, ns)).astype(int)) | {int(np.argmax(info))}
    for name in ('posterior_sample_2d.txt', 'posterior_sample_info_2d.txt'):        # '# ns' then one row per sample
        with open(os.path.join(data, name)) as src, open(os.path.join(tdata, name), 'w') as dst:
            dst.write(f'# {len(keep)}\n')
            k = 0
            for line in src:
                if line.startswith('#') or not line.strip():
                    continue
                if k in keep:
                    dst.write(line)
                k += 1
    for name in PER_SAMPLE_FILES:
        with open(os.path.join(data, name)) as src, open(os.path.join(tdata, name), 'w') as dst:
            k = 0
            for line in src:
                if k in keep:
                    dst.write(line)
                if not line.strip():
                    k += 1
    for name in ('para_names_2d.txt',):
        shutil.copy(os.path.join(data, name), tdata)
    shutil.copytree(os.path.join(run_dir, 'param'), os.path.join(thin_dir, 'param'), dirs_exist_ok=True)
    return len(keep), ns


def _limit_memory():
    import resource
    cap = int(YANRONG_MEMORY_GB * 1024 ** 3)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def _run_capped(code, args, cwd, log):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    with open(log, 'a') as fh:
        return subprocess.run([sys.executable, '-c', code] + args, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                              env=env, preexec_fn=_limit_memory).returncode


def param_copy(run_dir, file_dir, path):
    """param_line2d with an absolute FileDir (bbackend needs one); data file paths point back to the real run."""
    text = open(os.path.join(run_dir, 'param_line2d')).read()
    text = re.sub(r'^(FileDir\s+)\S+', lambda m: m.group(1) + os.path.abspath(file_dir) + '/', text, count=1, flags=re.M)
    for key in ('ContinuumFile', 'Line2DFile'):
        text = re.sub(rf'^({key}\s+)(\S+)', lambda m: m.group(1) + os.path.relpath(
            os.path.join(os.path.abspath(run_dir), m.group(2)), os.path.abspath(file_dir)), text, count=1, flags=re.M)
    with open(path, 'w') as fh:
        fh.write(text)


def yanrong_plots(run_dir, out_dir, temperature):
    """Yan-Rong's bbackend plots in out_dir/yanrong_plots (his code writes to the current folder). Returns (note, ESS)."""
    folder = os.path.join(out_dir, 'yanrong_plots')
    thin = os.path.join(folder, 'thinned_run')
    os.makedirs(folder, exist_ok=True)
    log = os.path.join(folder, 'yanrong_plots.log')
    open(log, 'w').close()
    kept, ns = thin_run(run_dir, thin, YANRONG_MAX_SAMPLES)
    print(f"Making Yan-Rong's plots with bbackend in {folder}\n"
          f"  (from {kept} of the {ns} posterior samples, to keep memory low; about a minute)...")
    param = os.path.join(folder, 'param_line2d_thinned')
    param_copy(run_dir, thin, param)
    rc = _run_capped(YANRONG_PLOTS, [param, os.path.join(os.path.abspath(run_dir), 'data', 'clouds.txt'),
                                     os.path.abspath(run_dir)], folder, log)
    _run_capped(YANRONG_CDNEST, [os.path.abspath(run_dir) + '/', f'{temperature:g}'], folder, log)
    shutil.rmtree(thin, ignore_errors=True)              # only the plots are kept
    os.remove(param)
    lines = open(log).read().splitlines()
    made = [l[5:] for l in lines if l.startswith('MADE ')]
    failed = [l[7:] for l in lines if l.startswith('FAILED ')]
    ess = next((l for l in lines if l.startswith('Effective sample size')), '')
    if rc and not made:
        tail = '\n'.join(lines[-3:])
        return f'bbackend did not run (is it installed? pip install it from brains_resources). See {log}:\n{tail}', ''
    note = (f'{len(made)} made in {folder} (results_2d, tran, clouds from {kept} of {ns} samples; '
            f'hist.png and cdnest from all)' + (f'; failed: {"; ".join(failed)}' if failed else ''))
    if any('drw.pdf' in f and 'dynamic range' in f for f in failed):
        note += ('\n  (drw.pdf fails when the continuum DRW parameters are fixed, FlagFixVar 1: nothing to plot)')
    return note, ess


# ================================================================ viewer

class Viewer:
    def __init__(self, title, rows, checks, figs, out_dir):
        self.root = tk.Tk()
        sw.style_window(self.root, fraction=sw.REVIEW_FRACTION, extra_width=sw.REVIEW_EXTRA_WIDTH)
        self.root.title(title)
        self.checks = checks
        pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(pane, padding=6)
        right = ttk.Frame(pane)
        pane.add(left, weight=0)
        pane.add(right, weight=1)

        ttk.Label(left, text='Results (median, 68% range)', font=('TkDefaultFont', sw.FONT_SIZE, 'bold')).pack(anchor='w')
        tree = ttk.Treeview(left, columns=('b', 'c'), show='tree headings', height=len(rows), selectmode='none')
        tree.heading('#0', text='')
        tree.heading('b', text='BRAINS')
        tree.heading('c', text='CCF')
        tree.column('#0', width=330)
        tree.column('b', width=260, anchor='w')
        tree.column('c', width=300, anchor='w')
        for q, bv, cv in rows:
            tree.insert('', 'end', text=q, values=(bv, cv))
        tree.pack(anchor='w', fill=tk.X)

        ttk.Label(left, text='Checks  (click one to see what it means)', padding=(0, 12, 0, 0),
                  font=('TkDefaultFont', sw.FONT_SIZE, 'bold')).pack(anchor='w')
        self.ctree = ttk.Treeview(left, columns=('v',), show='tree headings', height=len(checks), selectmode='browse')
        self.ctree.heading('#0', text='')
        self.ctree.heading('v', text='')
        self.ctree.column('#0', width=420)
        self.ctree.column('v', width=470, anchor='w')
        for status, col in STATUS_COLORS.items():
            self.ctree.tag_configure(status, foreground=col)
        for k, ch in enumerate(checks):
            self.ctree.insert('', 'end', iid=str(k), text=f'{ch["status"]:6}  {ch["name"]}', values=(ch['value'],),
                              tags=(ch['status'],))
        self.ctree.pack(anchor='w', fill=tk.X)
        self.ctree.bind('<<TreeviewSelect>>', lambda e: self.explain(int(self.ctree.selection()[0])))
        self.text = tk.Text(left, wrap='word', height=10, relief='flat', background=self.root.cget('background'))
        self.text.pack(anchor='w', fill=tk.BOTH, expand=True, pady=(6, 0))
        bottom = ttk.Frame(left)
        bottom.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(bottom, text=f'Report and plots saved in: {out_dir}', wraplength=880, foreground='grey').pack(anchor='w')
        ttk.Button(bottom, text='Close', command=self.root.destroy).pack(anchor='w', ipady=5, pady=(6, 0))

        nb = ttk.Notebook(right)
        nb.pack(fill=tk.BOTH, expand=True)
        for key, label in PLOTS:
            tab = ttk.Frame(nb)
            nb.add(tab, text=label)
            canvas = FigureCanvasTkAgg(figs[key], master=tab)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            canvas.draw()
        first_bad = next((k for k, ch in enumerate(checks) if ch['status'] == 'BAD'), 0)
        self.ctree.selection_set(str(first_bad))
        self.explain(first_bad)

    def explain(self, k):
        ch = self.checks[k]
        self.text.configure(state='normal')
        self.text.delete('1.0', tk.END)
        self.text.insert(tk.END, f'{ch["status"]}: {ch["name"]}\n', ('head',))
        self.text.insert(tk.END, ch['why'])
        self.text.tag_configure('head', foreground=STATUS_COLORS[ch['status']], font=('TkDefaultFont', sw.FONT_SIZE, 'bold'))
        self.text.configure(state='disabled')


# ================================================================ settings + main

def default_model(v, object_dir):
    """The first model typed in make_brains_input.py's 'BLR models to run' box."""
    first = str(v.get('brains_models', '6')).replace(',', ' ').replace('-', ' ').split()
    return first[0] if first else '6'


def default_run_dir(v, object_dir):
    return os.path.join(v.get('brains_input_dir', 'brains_input'), v.get('season', 'season1'),
                        f"model{v.get('brains_model') or default_model(v, object_dir)}")


def run_dir_problem(path):
    for need in ('param_line2d', os.path.join('data', 'posterior_sample_2d.txt'), os.path.join('data', 'tran2d_rec.txt')):
        if not os.path.exists(os.path.join(path, need)):
            return f'no {need} here: is this the folder BRAINS ran in, with its data/ results copied back?'
    return None


FIELDS = [
    sw.SEASON,
    sw.Field('brains_model', 'BLR model', 'choice', default_model, 'which model run to analyse (one at a time)',
             options=tuple(str(m) for m in range(1, 10))),
    sw.Field('brains_run_dir', 'BRAINS run folder', 'dir', default_run_dir,
             'the folder BRAINS ran in, with data/ results copied back', check=run_dir_problem),
    sw.Field('ccf_dir', 'CCF results folder', 'dir', 'ccf', 'from ccf_lags.py; reads <this>/<season>/'),
    sw.Field('ccf_em', 'CCF error method', 'choice', 'm0', 'which ccf_whole_line_<m#>.txt to compare (see Notes)',
             options=('m0', 'm1', 'm2', 'm3', 'm4')),
    sw.Field('lsf', 'Instrumental FWHM (km/s)', 'float', 925, 'removed from the line widths (MAHA: 925)'),
    sw.Field('nboot', 'Line-width bootstraps', 'int', 500, 'pixel bootstraps of the RMS profile'),
    sw.Field('yanrong', "Also make Yan-Rong's plots", 'bool', 'yes', 'his bbackend code, unchanged (about a minute)'),
    sw.Field('after_dir', 'Output folder', 'outdir', 'after_brains', 'results go in <this>/<season>/model<N>/'),
]


def get_settings():
    if len(sys.argv) == 1:
        v = sw.ask_settings('analyze_brains.py', FIELDS,
                            'After BRAINS: mass and lag from BRAINS next to the CCF ones, with checks.',
                            notes=sw.ERROR_METHODS_NOTE)
        v['ccf_season_dir'] = os.path.join(v['ccf_dir'], v['season'])
        v['out_dir'] = os.path.join(v['after_dir'], v['season'], f"model{v['brains_model']}")
        v['window'] = True
        return argparse.Namespace(**v)
    parser = argparse.ArgumentParser(description='After BRAINS: mass and lag, BRAINS vs CCF. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('brains_run_dir', help='the folder BRAINS ran in (param_line2d + data/ results)')
    parser.add_argument('out_dir', help='where the report and plots go')
    parser.add_argument('--ccf', dest='ccf_season_dir', default='', help='ccf_lags.py results folder for the season')
    parser.add_argument('-em', dest='ccf_em', default='m0', help='CCF error method (default m0)')
    parser.add_argument('--season', default='', help='name used in the file names (default: the run folder name)')
    parser.add_argument('--lsf', type=float, default=925.0, help='instrumental FWHM in km/s (default 925)')
    parser.add_argument('--nboot', type=int, default=500, help='line-width bootstraps (default 500)')
    parser.add_argument('--no-yanrong', dest='yanrong', action='store_false', help="skip Yan-Rong's bbackend plots")
    parser.add_argument('--no-window', dest='window', action='store_false', help='write the files, no viewer window')
    a = parser.parse_args()
    a.season = a.season or os.path.basename(os.path.normpath(a.brains_run_dir))
    problem = run_dir_problem(a.brains_run_dir)
    if problem:
        sys.exit(f'{a.brains_run_dir}: {problem}')
    return a


def main():
    a = get_settings()
    rng = np.random.default_rng(42)
    os.makedirs(a.out_dir, exist_ok=True)
    print(f'Reading the BRAINS run in {a.brains_run_dir} ...')
    b = load_brains(a.brains_run_dir)
    c = load_ccf(a.ccf_season_dir, a.ccf_em, b['z'], rng) if a.ccf_season_dir else None
    if c is None:
        print(f'No CCF results (ccf_whole_line_{a.ccf_em}.txt) in "{a.ccf_season_dir}": BRAINS only.')
    elif b['em'] and b['em'] != a.ccf_em:
        print(f'Note: BRAINS fit the {b["em"]} line file, the CCF used {a.ccf_em}.')
    print(f'Measuring the RMS line widths ({a.nboot} bootstraps) ...')
    w = line_widths(b, a.lsf, a.nboot)
    res = {}
    if c:
        for key in ('sigma', 'fwhm'):
            res[f'vp_{key}'] = virial_product(c['lag_rest'], w[key])
            res[f'logf_{key}'] = implied_log_f(b['mass'], res[f'vp_{key}'], rng)
        res['mass_sigma'] = F_SIGMA * res['vp_sigma']
        res['mass_fwhm'] = F_FWHM * res['vp_fwhm']
    checks = make_checks(b, c, res)
    rows = results_table(b, c, w, res)

    tag = f'{a.season}_model{b["blr_model"]}_{b["em"] or a.ccf_em}'
    yr_note, ess = ('skipped', '')
    if a.yanrong:
        yr_note, ess = yanrong_plots(a.brains_run_dir, a.out_dir, b['temperature'])
        print(yr_note)
        if ess:
            checks.insert(2, check('INFO', 'BRAINS: effective sample size', f"{float(ess.split('=')[-1]):.0f}",
                'From Yan-Rong\'s post-processing (cdnest.pdf): roughly how many independent samples the nested '
                'sampling run contains at this temperature. It should be comparable to the number of posterior '
                'samples; much smaller means the run is dominated by a few samples.'))
    report = os.path.join(a.out_dir, f'after_brains_{tag}.txt')
    write_report(report, a, b, c, w, rows, checks, yr_note)
    figs = make_figures(b, c, w, res)
    for key, fig in figs.items():
        fig.savefig(os.path.join(a.out_dir, f'after_brains_{tag}_{key}.png'), dpi=110, bbox_inches='tight')

    print()
    print(open(report).read().split('# ---------------- checks')[0])
    for ch in checks:
        print(f'  [{ch["status"]:5}] {ch["name"]}: {ch["value"]}')
    print(f'\nReport: {report}')
    if a.window:
        Viewer(f'analyze_brains.py -- {a.season}, BLR model {b["blr_model"]}', rows, checks, figs, os.path.abspath(a.out_dir)).root.mainloop()


if __name__ == '__main__':
    main()
