"""
sub_nar.py -- subtract the narrow lines ([OIII] 5007, 4959, narrow H-beta) and the AGN continuum
from every night of a season, checking each fit in a review window.

Originally by Thea Zastrocky, modified by Aidan Ferguson (2024).
Rewritten Nov 2026 (ADG): MW extinction correction; [OIII] fitted FIRST, each line in a range you set
with its own local straight line (as in the REU narrow-line notebook), THEN a straight-line or
power-law continuum on the [OIII]-free spectrum; review window instead of terminal y/n;
error methods m0, m1, m4 as before (m4 now one numpy step); MCMC options (m2, m3) removed.

For each night (method A: every night fitted on its own):
  1. read <night>_combined.txt (observed frame), correct for Milky Way extinction (flux and error times
     the factor in the *_lambda.txt file, at observed wavelengths), shift to rest frame (z from `parameters`)
  2. [OIII] 5007, in its range: local straight line through the median flux of the 3 pixels just below
     and just above the range, Gaussian fitted on top of it, Gaussian subtracted over the range
  3. [OIII] 4959, in its range, on the 5007-subtracted spectrum: same, with shift and width fixed to 5007's
     (height free, starting at 5007/2.98)
  4. continuum -- straight line a*wave + b, or power law c*wave**a -- fitted between your two limits on the
     [OIII]-subtracted spectrum and subtracted. If that makes any H-beta bin negative, the continuum is
     lowered by 1.25 x the most negative value (as before).
  5. narrow H-beta (shift and width tied to 5007's), chosen per night:
       ratio  5007's Gaussian with 1/R of its height (R = 10 is the original method), subtracted in hb_1..hb_2
       fit    REU-style: in an H-beta window you set (starts at hb_1..hb_2), fit narrow H-beta (height 5007/R,
              R fitted, allowed 1-15 as in the REU notebook) + broad H-beta (two Gaussians + a constant);
              only the narrow part is subtracted
  6. write the result (REST frame) three times, with three kinds of error in the H-beta window:
       m0  the spectrum's own error (no continuum-fit error)          <- used in earlier BRAINS runs
       m1  m0 (+) continuum-fit error by error propagation from the fit's covariance matrix
       m2  [only with the MCMC switch] m0 (+) spread of the continuum models of an MCMC of the continuum fit
           (emcee through lmfit: burn 150, steps 1000, as before): standard deviation at each wavelength,
           or half the 68.3% range where |skew| > 2
       m3  [only with the MCMC switch] m0 (+) error propagation as m1, with the MCMC's covariance matrix
           (the old version asked you to type the correlation in, and its power-law formula had an
           operator-order bug: both fixed)
       m4  m0 (+) spread of 100,000 continuum models with the fit parameters drawn UNIFORMLY within
           +/- 1 sigma, independently. Kept as before so results stay comparable. The fit parameters are
           strongly correlated (slope and intercept: -1.000), and drawing them independently ignores that,
           so m4 OVERestimates the error. TON1187 season 2, H-beta window, total error / m0:
           m1 = m2 = 1.00; m3 = 1.00 (linear) / 1.04 (power); m4 = 1.06 (linear) / ~4.5 (power).

The review window:
  * starts on the SEASON MEAN spectrum: mark the [OIII] ranges (drag on plot 1) and the continuum range
    (drag on plot 2) -- dragging only marks the range and fills in its exact limits; Refit fits with them --
    then "Use these ranges for all nights"
  * click any night in the list to see its fits; drag or type to change its ranges; Refit
  * Accept (or Enter) writes that night's files and moves on; you can go back and redo any night
  * progress is saved as you go (sub_nar_progress.txt), so you can stop and come back
  * Finish writes the list files once every night is accepted

Usage (from software/):
  python sub_nar.py                        <- opens the setup window (settings remembered per object)
  python sub_nar.py ../TON1187/ ../TON1187/nar_sub/ season2 --lambda-file ../TON1187/ton1187_lambda.txt

Writes, in <nar_sub folder>/<season>/:
  <night>_combined.txt.nar_sub_m0 / _m1 / _m4   wave,flux,err   (rest frame, comma separated)
  nar_sub_combined.txt_<season>_m0 / _m1 / _m4  lists of those files (for brains_and_int_hb.py)
  <date>_sub.pdf                                the accepted fit of each night
  sub_nar_progress.txt                          status and ranges of every night
"""

import os
import sys
import glob
import argparse
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from lmfit import minimize, Parameters
from scipy.stats import skew
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import brains_tools as bt
import setup_window as sw

sw.style_plots()

ERROR_METHODS = ('m0', 'm1', 'm4')
MCMC_METHODS = ('m2', 'm3')       # only with the MCMC switch on (slow)
N_M4 = 100000                     # number of random continuum models for m4 (as before)
MCMC_BURN, MCMC_STEPS, MCMC_THIN = 150, 1000, 1   # emcee settings of the old sub_nar.py (m2, m3)
SIDE_PIXELS = 3                   # pixels on each side of an [OIII] range that set its local straight line
MEAN = '-- season mean --'        # first row of the night list
# one night's choices, in this order (also the columns of sub_nar_progress.txt after the status)
CHOICE_KEYS = ('model', 'lo', 'hi', 'o5_lo', 'o5_hi', 'o4_lo', 'o4_hi', 'hb_mode', 'hb_ratio', 'h_lo', 'h_hi')
TEXT_KEYS = ('model', 'hb_mode')  # the choices that are words, not numbers


# ================================================================ science

def read_night(path, lambda_file, z):
    """One night: rest-frame wavelength, extinction-corrected flux and error."""
    wave_obs, flux, err = bt.read_columns(path)
    flux, err = bt.correct_extinction(wave_obs, flux, err, lambda_file)
    return wave_obs / (1 + z), flux, err


def gaussian(wave, center, peak, sigma):
    return peak * np.exp(-0.5 * (wave - center)**2 / sigma**2)


def local_line(wave, flux, lo, hi):
    """Straight line through the median flux of the SIDE_PIXELS pixels just below lo and just above hi."""
    below = np.where(wave < lo)[0][-SIDE_PIXELS:]
    above = np.where(wave > hi)[0][:SIDE_PIXELS]
    wl, fl = np.mean(wave[below]), np.median(flux[below])
    wr, fr = np.mean(wave[above]), np.median(flux[above])
    return fl + (fr - fl) * (wave - wl) / (wr - wl)


def fit_gaussian(wave, flux, err, center, params):
    """Fit peak/shift/sigma of a Gaussian at center+shift (lmfit Parameters). Returns {peak, shift, sigma}."""
    def resid(p, w, f, e):
        v = p.valuesdict()
        return (f - gaussian(w, center + v['shift'], v['peak'], v['sigma'])) / e
    out = minimize(resid, params, args=(wave, flux, err))
    return {k: out.params[k].value for k in ('peak', 'shift', 'sigma')}


def subtract_oiii(wave, flux, err, c):
    """Steps 2-3: remove [OIII] 5007 then 4959, each in its own range on its own local straight line."""
    sel5 = bt.in_window(wave, c['o5_lo'], c['o5_hi'])
    line5 = local_line(wave, flux, c['o5_lo'], c['o5_hi'])
    p5 = Parameters()
    p5.add('peak', value=max(np.max((flux - line5)[sel5]), 1e-16), max=1e-12, min=1e-16)
    p5.add('shift', value=1.0, min=-15, max=15)
    p5.add('sigma', value=8.0, min=1.0, max=30.0)
    fit5 = fit_gaussian(wave[sel5], (flux - line5)[sel5], err[sel5], 5007, p5)
    prof5 = np.where(sel5, gaussian(wave, 5007 + fit5['shift'], fit5['peak'], fit5['sigma']), 0)
    after5 = flux - prof5

    sel4 = bt.in_window(wave, c['o4_lo'], c['o4_hi'])
    line4 = local_line(wave, after5, c['o4_lo'], c['o4_hi'])
    p4 = Parameters()
    p4.add('peak', value=fit5['peak'] / 2.98)        # no bounds: lmfit's bound rescaling fails at ~1e-16 fluxes
    p4.add('shift', value=fit5['shift'], vary=False)
    p4.add('sigma', value=fit5['sigma'], vary=False)
    fit4 = fit_gaussian(wave[sel4], (after5 - line4)[sel4], err[sel4], 4959, p4)
    prof4 = np.where(sel4, gaussian(wave, 4959 + fit4['shift'], fit4['peak'], fit4['sigma']), 0)

    return dict(sel5=sel5, line5=line5, prof5007=prof5, fit5007=fit5,
                sel4=sel4, line4=line4, prof4959=prof4, fit4959=fit4, after_oiii=after5 - prof4)


def continuum(model, values, wave):
    """Continuum model: 'linear' -> a*wave + b,  'power' -> c*wave**a."""
    if model == 'power':
        return values['c'] * wave**values['a']
    return values['a'] * wave + values['b']


def continuum_gradient(model, values, wave):
    """Derivatives of the continuum with respect to its two parameters (same order as the fit)."""
    if model == 'power':
        a, c = values['a'], values['c']
        return c * np.log(wave) * wave**a, wave**a
    return wave, np.ones_like(wave)


def fit_continuum(wave, flux, err, lo, hi, model):
    """Least-squares continuum fit between lo and hi (rest frame). Returns the lmfit result."""
    sel = (wave >= lo) & (wave <= hi)
    params = Parameters()
    if model == 'power':
        params.add('a', value=-0.2)
        params.add('c', value=1e-13)
    else:
        params.add('a', value=0.0)
        params.add('b', value=np.median(flux[sel]))
    resid = lambda p, w, f, e: (f - continuum(model, p.valuesdict(), w)) / e
    return minimize(resid, params, args=(wave[sel], flux[sel], err[sel]), scale_covar=False)


def methods(mcmc):
    """The error methods written: m0 m1 m4, plus m2 m3 with the MCMC switch on."""
    return tuple(sorted(ERROR_METHODS + (MCMC_METHODS if mcmc else ())))


def mcmc_continuum(wave, flux, err, lo, hi, model, start):
    """MCMC (emcee, through lmfit, as in the old sub_nar.py) of the continuum fit between lo and hi,
    starting from the least-squares result `start`. Returns the lmfit result (flatchain = the samples)."""
    sel = (wave >= lo) & (wave <= hi)
    resid = lambda p, w, f, e: (f - continuum(model, p.valuesdict(), w)) / e
    return minimize(resid, start.params, method='emcee', nan_policy='omit', burn=MCMC_BURN, steps=MCMC_STEPS,
                    thin=MCMC_THIN, progress=False, args=(wave[sel], flux[sel], err[sel]),
                    run_mcmc_kwargs={'skip_initial_state_check': True})


def subtract_night(wave, flux, err, p, c):
    """Steps 2-5 for one spectrum (rest frame); c = one night's choices (CHOICE_KEYS).

    Returns a dict with everything needed to plot and save.
    """
    r = dict(wave=wave, flux_in=flux, err=err, **c)
    r.update(subtract_oiii(wave, flux, err, c))

    out = fit_continuum(wave, r['after_oiii'], err, c['lo'], c['hi'], c['model'])
    cont = continuum(c['model'], out.params.valuesdict(), wave)
    hb = bt.in_window(wave, p['hb_1'], p['hb_2'])
    sub = r['after_oiii'] - cont
    r['offset'] = 0.0
    if np.any(sub[hb] < 0):                          # keep H-beta positive, as before
        r['offset'] = -1.25 * sub[hb].min()
        cont = cont - r['offset']
        sub = r['after_oiii'] - cont

    r.update(cont_fit=out, cont=cont, hb=hb, after_cont=sub)
    r.update(narrow_hbeta(wave, sub, err, hb, r['fit5007'], c))
    r['final'] = sub - r['profhb']
    return r


HB_RATIO_RANGE = (1.0, 15.0)     # allowed 5007 / narrow H-beta height ratio in 'fit' mode (as in the REU notebook)
KMS_TO_A = 4861.0 / 2.998e5      # 1 km/s at H-beta, in Angstrom


def narrow_hbeta(wave, flux, err, hb, f5, c):
    """Step 5, two ways (narrow H-beta always has [OIII] 5007's shift and width):

    'ratio' : height = 5007's / hb_ratio (hb_ratio = 10 is the original method); subtracted over
              the H-beta window hb_1..hb_2
    'fit'   : REU-style. In h_lo..h_hi, fit  narrow H-beta (height = 5007's / R, R fitted)
              + broad H-beta (two Gaussians, centers inside the range, widths >= 1000 km/s) + a constant.
              Only the narrow part is subtracted (over h_lo..h_hi); the broad model is there so the
              narrow height is measured on the curved broad line instead of a straight line.
    """
    center, sigma = 4861 + f5['shift'], f5['sigma']
    if c['hb_mode'] == 'ratio':
        prof = np.where(hb, gaussian(wave, center, f5['peak'] / c['hb_ratio'], sigma), 0)
        return dict(profhb=prof, hb_height=f5['peak'] / c['hb_ratio'], selh=None, broad=None)

    selh = bt.in_window(wave, c['h_lo'], c['h_hi'])
    w, f, e = wave[selh], flux[selh], err[selh]
    scale = np.max(np.abs(f))                         # fit numbers near 1, not 1e-15 (lmfit bounds need that)
    f, e, peak5 = f / scale, e / scale, f5['peak'] / scale
    narrow_shape = gaussian(w, center, 1.0, sigma)

    def model(v, w):
        broad = (gaussian(w, v['c1'], v['h1'], v['s1']) + gaussian(w, v['c2'], v['h2'], v['s2']) + v['const'])
        return peak5 / v['ratio'] * narrow_shape, broad

    def resid(p, w, f, e):
        narrow, broad = model(p.valuesdict(), w)
        return (f - narrow - broad) / e

    lo_s, hi_s = 1000 * KMS_TO_A, 15000 * KMS_TO_A
    p = Parameters()
    p.add('ratio', value=min(max(c['hb_ratio'], HB_RATIO_RANGE[0]), HB_RATIO_RANGE[1]),
          min=HB_RATIO_RANGE[0], max=HB_RATIO_RANGE[1])
    p.add('h1', value=0.5 * f.max(), min=0)
    p.add('c1', value=4861.0, min=c['h_lo'], max=c['h_hi'])
    p.add('s1', value=2000 * KMS_TO_A, min=lo_s, max=hi_s)
    p.add('h2', value=0.5 * f.max(), min=0)
    p.add('c2', value=4861.0, min=c['h_lo'], max=c['h_hi'])
    p.add('s2', value=4000 * KMS_TO_A, min=lo_s, max=hi_s)
    p.add('const', value=0.0)
    out = minimize(resid, p, args=(w, f, e))
    v = out.params.valuesdict()

    narrow, broad = model(v, w)
    prof = np.zeros_like(wave)
    prof[selh] = narrow * scale
    full_broad = np.full_like(wave, np.nan)
    full_broad[selh] = broad * scale
    return dict(profhb=prof, hb_height=f5['peak'] / v['ratio'], selh=selh, broad=full_broad,
                hb_fit=out, at_limit=np.isclose(v['ratio'], HB_RATIO_RANGE, rtol=1e-3).any())


def error_arrays(r, mcmc=False):
    """{'m0': err, 'm1': ..., 'm4': ...}: the error array written for each method (step 6).
    With mcmc=True also m2 and m3 (one MCMC of the continuum fit, shared by both)."""
    out, model, err, wave, hb = r['cont_fit'], r['model'], r['err'], r['wave'], r['hb']
    errors = {m: err.copy() for m in methods(mcmc)}
    covar = out.covar
    if covar is None:
        print('  (continuum fit has no covariance matrix; m1 and m4 = m0 for this night)')
        return errors
    values = out.params.valuesdict()
    w = wave[hb]

    # m1: error propagation with the covariance matrix
    g0, g1 = continuum_gradient(model, values, w)
    model_err = np.sqrt(np.abs(covar[0][0] * g0**2 + covar[1][1] * g1**2 + 2 * covar[1][0] * g0 * g1))
    errors['m1'][hb] = np.sqrt(err[hb]**2 + model_err**2)

    # m4: parameters drawn uniformly within +/- 1 sigma, independently (as before), N_M4 models at once
    rng = np.random.default_rng()
    names = list(values)
    d0 = rng.uniform(-1, 1, N_M4)[:, None] * np.sqrt(abs(covar[0][0]))
    d1 = rng.uniform(-1, 1, N_M4)[:, None] * np.sqrt(abs(covar[1][1]))
    models = continuum(model, {names[0]: values[names[0]] + d0, names[1]: values[names[1]] + d1}, w)
    errors['m4'][hb] = np.sqrt(err[hb]**2 + models.std(axis=0)**2)

    if mcmc:
        chain_fit = mcmc_continuum(wave, r['after_oiii'], err, r['lo'], r['hi'], model, out)
        chain = chain_fit.flatchain[names].to_numpy()
        # m2: a continuum model for every MCMC sample; spread at each wavelength (as before: standard
        #     deviation, or half the 68.3% range where the spread is very skewed, |skew| > 2)
        models = continuum(model, {names[0]: chain[:, :1], names[1]: chain[:, 1:2]}, w)
        spread = models.std(axis=0)
        lo_q, hi_q = np.quantile(models, ((1 - 0.683) / 2, 1 - (1 - 0.683) / 2), axis=0)
        skewed = np.abs(skew(models, axis=0)) > 2
        spread[skewed] = ((hi_q - lo_q) / 2)[skewed]
        errors['m2'][hb] = np.sqrt(err[hb]**2 + spread**2)
        # m3: error propagation (as m1) with the MCMC's covariance matrix, correlation included.
        #     (The old version asked you to type the correlation in, and its power-law formula had an
        #     operator-order bug; both fixed here.)
        cov = np.cov(chain.T)
        g0, g1 = continuum_gradient(model, chain_fit.params.valuesdict(), w)
        model_err = np.sqrt(np.abs(cov[0][0] * g0**2 + cov[1][1] * g1**2 + 2 * cov[1][0] * g0 * g1))
        errors['m3'][hb] = np.sqrt(err[hb]**2 + model_err**2)
    return errors


# ================================================================ files

def nar_sub_name(night, m):
    return f'{night}.nar_sub_{m}'


def write_night(nardir, night, r, mcmc=False):
    """Write the nar_sub files of one night, one per error method (rest frame, comma separated)."""
    for m, e in error_arrays(r, mcmc).items():
        np.savetxt(os.path.join(nardir, nar_sub_name(night, m)),
                   np.column_stack([r['wave'], r['final'], e]), delimiter=',', fmt='%.10g')


def write_lists(nardir, season, nights, mcmc=False):
    for m in methods(mcmc):
        with open(os.path.join(nardir, f'nar_sub_combined.txt_{season}_{m}'), 'w') as fh:
            fh.writelines(nar_sub_name(n, m) + '\n' for n in nights)


def read_progress(path, default):
    """{night: (status, choices)} from sub_nar_progress.txt; the DEFAULT row gives the season default.

    Rows are  night  status  key=value key=value ...  Choices missing from a row take the default
    (e.g. narrow H-beta 'ratio' 10 = the method those nights were done with).
    Older plain-column rows: 7 choices (Nov 11, [OIII] first, as now) keep their status;
    3 choices (Nov 10, [OIII] fitted after the continuum) go back to 'pending'.
    """
    progress = {}
    if not os.path.isfile(path):
        return progress
    for line in open(path):
        parts = line.split()
        if len(parts) < 2 or line.startswith('#'):
            continue
        night, status, rest = parts[0], parts[1], parts[2:]
        if all('=' in x for x in rest):
            c = dict(default, **dict(x.split('=', 1) for x in rest))
        else:                                                 # old plain-column rows
            old_keys = ('model', 'lo', 'hi', 'o5_lo', 'o5_hi', 'o4_lo', 'o4_hi')
            c = dict(default, **dict(zip(old_keys, rest)))
            if len(rest) < len(old_keys):
                status = 'pending'
        progress[night] = (status, {k: v if k in TEXT_KEYS else float(v) for k, v in c.items()})
    return progress


def write_progress(path, default, progress):
    with open(path, 'w') as fh:
        fh.write('# night  status  key=value ...   (written by sub_nar.py; ranges in rest-frame A)\n')
        for night, (status, c) in [('DEFAULT', ('-', default))] + list(progress.items()):
            values = ' '.join(f'{k}={c[k]}' if k in TEXT_KEYS else f'{k}={c[k]:g}' for k in CHOICE_KEYS)
            fh.write(f'{night}  {status}  {values}\n')


# ================================================================ review window

class ReviewWindow:
    def __init__(self, arg, nights, p):
        self.arg, self.nights, self.p = arg, list(nights), p
        self.nardir = os.path.join(arg.nar_sub_dir, arg.season)
        os.makedirs(self.nardir, exist_ok=True)
        self.progress_file = os.path.join(self.nardir, 'sub_nar_progress.txt')

        start = dict(model=arg.cont_model, lo=arg.cont_lo, hi=arg.cont_hi,
                     o5_lo=p['oiii_1'], o5_hi=p['oiii_2'], o4_lo=p['oiii4959_l'], o4_hi=p['oiii4959_r'],
                     hb_mode='ratio', hb_ratio=10.0, h_lo=p['hb_1'], h_hi=p['hb_2'])
        saved = read_progress(self.progress_file, start)
        self.default = saved.pop('DEFAULT', ('-', start))[1]
        self.progress = {n: list(saved.get(n, ('pending', dict(self.default)))) for n in self.nights}
        self.spectra = {n: read_night(os.path.join(arg.spectra_dir, n), arg.lambda_file, p['z']) for n in self.nights}
        self.spectra[MEAN] = self.mean_spectrum()
        self.current, self.result, self.preview = None, None, {}

        self.root = tk.Tk()
        sw.style_window(self.root, fraction=sw.REVIEW_FRACTION, extra_width=sw.REVIEW_EXTRA_WIDTH,
                        extra_height=sw.REVIEW_EXTRA_HEIGHT)
        self.root.title(f'sub_nar.py -- {arg.season}: [OIII] + continuum + narrow H-beta subtraction')
        self.root.protocol('WM_DELETE_WINDOW', self.quit)
        self._build()
        self.select(MEAN)

    def mean_spectrum(self):
        """Average of all nights (same wavelength grid); error = sqrt(sum err^2) / N."""
        waves, fluxes, errs = zip(*self.spectra.values())
        return waves[0], np.mean(fluxes, axis=0), np.sqrt(np.sum(np.square(errs), axis=0)) / len(errs)

    def choices(self, name):
        return self.default if name == MEAN else self.progress[name][1]

    # ---- layout
    def _build(self):
        left = ttk.Frame(self.root, padding=4)
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.tree = ttk.Treeview(left, columns=('status', 'range'), show='tree headings', height=28, selectmode='browse')
        self.tree.heading('#0', text='night')
        self.tree.heading('status', text='status')
        self.tree.heading('range', text='continuum')
        self.tree.column('#0', width=150)
        self.tree.column('status', width=95, anchor=tk.CENTER)
        self.tree.column('range', width=120, anchor=tk.CENTER)
        self.tree.pack(fill=tk.Y, expand=True)
        self.tree.tag_configure('accepted', foreground='green4')
        self.tree.tag_configure('pending', foreground='grey30')
        self.tree.insert('', tk.END, iid=MEAN, text=MEAN, values=('', ''))
        for n in self.nights:
            self.tree.insert('', tk.END, iid=n, text=n.split('_')[0])
        self.tree.bind('<<TreeviewSelect>>', lambda e: self.select(self.tree.selection()[0]) if self.tree.selection() else None)
        self.count = ttk.Label(left, text='', width=24)
        self.count.pack(pady=4)

        right = ttk.Frame(self.root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # controls are packed FIRST, from the bottom up, so the plots get whatever height is left
        # (packed last, they would be cut off in a small window)
        self.vars = {k: tk.StringVar() for k in CHOICE_KEYS}
        self.message = ttk.Label(right, text='', foreground='grey30', width=80, wraplength=880, anchor='w', justify=tk.LEFT)
        self.message.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=(0, 4))

        tall = dict(ipady=5)                   # taller boxes and buttons in the input area
        buttons = ttk.Frame(right, padding=(4, 8))
        buttons.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Button(buttons, text='Refit', command=self.refit).pack(side=tk.LEFT, padx=(0, 6), **tall)
        self.accept_button = ttk.Button(buttons, text='Accept (Enter)', command=self.accept, width=28)
        self.accept_button.pack(side=tk.LEFT, padx=6, **tall)
        ttk.Button(buttons, text='Finish', command=self.finish).pack(side=tk.RIGHT, padx=4, **tall)
        ttk.Button(buttons, text='Quit (progress saved)', command=self.quit).pack(side=tk.RIGHT, padx=4, **tall)

        ranges = ttk.LabelFrame(right, text=' Fit ranges (A, rest frame) -- type, or drag on a plot, then Refit ',
                                padding=(10, 6))
        ranges.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=(6, 0))
        row_oiii, row_cont, row_hb = (ttk.Frame(ranges, padding=(2, 7)) for _ in range(3))
        for row in (row_oiii, row_cont, row_hb):
            row.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(row_oiii, text='[OIII] 4959', width=13).pack(side=tk.LEFT)
        self._entry(row_oiii, 'o4_lo', 'to', 'o4_hi')
        ttk.Label(row_oiii, text='   5007').pack(side=tk.LEFT)
        self._entry(row_oiii, 'o5_lo', 'to', 'o5_hi')
        ttk.Label(row_oiii, text='   plot 1 drag sets:').pack(side=tk.LEFT)
        self.drag_target = tk.StringVar(value='4959')
        for line in ('4959', '5007'):
            ttk.Radiobutton(row_oiii, text=line, value=line, variable=self.drag_target).pack(side=tk.LEFT, padx=2)

        ttk.Label(row_cont, text='Continuum', width=13).pack(side=tk.LEFT)
        ttk.Combobox(row_cont, textvariable=self.vars['model'], values=('linear', 'power'), state='readonly',
                     width=7).pack(side=tk.LEFT, **tall)
        ttk.Label(row_cont, text='  from').pack(side=tk.LEFT)
        self._entry(row_cont, 'lo', 'to', 'hi')
        ttk.Label(row_cont, text='  (plot 2)').pack(side=tk.LEFT)

        ttk.Label(row_hb, text='Narrow H-beta', width=13).pack(side=tk.LEFT)
        ttk.Combobox(row_hb, textvariable=self.vars['hb_mode'], values=('ratio', 'fit'), state='readonly',
                     width=6).pack(side=tk.LEFT, **tall)
        ttk.Label(row_hb, text='  fit window').pack(side=tk.LEFT)
        self._entry(row_hb, 'h_lo', 'to', 'h_hi')
        ttk.Label(row_hb, text='  (plot 3)    ratio mode: 5007 /').pack(side=tk.LEFT)
        ttk.Entry(row_hb, textvariable=self.vars['hb_ratio'], width=5).pack(side=tk.LEFT, **tall)

        self.fig = Figure(figsize=(9, 5))
        self.axes = [self.fig.add_subplot(2, 2, i) for i in range(1, 5)]
        self.fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.90, hspace=0.38, wspace=0.22)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.span_oiii = SpanSelector(self.axes[0], self.on_drag_oiii, 'horizontal', useblit=True,
                                      props=dict(alpha=0.25, facecolor='tab:green'))
        self.span_cont = SpanSelector(self.axes[1], self.on_drag_cont, 'horizontal', useblit=True,
                                      props=dict(alpha=0.25, facecolor='tab:orange'))
        self.span_hb = SpanSelector(self.axes[2], self.on_drag_hb, 'horizontal', useblit=True,
                                    props=dict(alpha=0.25, facecolor='tab:red'))
        self.root.bind('<Return>', lambda e: self.accept())
        self.refresh_list()

    def _entry(self, parent, key_lo, word, key_hi):
        ttk.Entry(parent, textvariable=self.vars[key_lo], width=7).pack(side=tk.LEFT, ipady=5)
        ttk.Label(parent, text=f' {word} ').pack(side=tk.LEFT)
        ttk.Entry(parent, textvariable=self.vars[key_hi], width=7).pack(side=tk.LEFT, ipady=5)

    # ---- list
    def refresh_list(self):
        for n in self.nights:
            status, c = self.progress[n]
            self.tree.item(n, values=(status, f'{c["lo"]:g}-{c["hi"]:g}' + (' p' if c['model'] == 'power' else '')),
                           tags=(status,))
        c = self.default
        self.tree.item(MEAN, values=('default', f'{c["lo"]:g}-{c["hi"]:g}' + (' p' if c['model'] == 'power' else '')))
        done = sum(self.progress[n][0] == 'accepted' for n in self.nights)
        self.count.config(text=f'{done} of {len(self.nights)} nights accepted')

    def select(self, name):
        if self.tree.selection() != (name,):
            self.tree.selection_set(name)
            return                                          # the selection event calls select again
        self.current = name
        for k, v in self.choices(name).items():
            self.vars[k].set(v if k in TEXT_KEYS else f'{v:g}')
        self.accept_button.config(text='Use these ranges for all nights' if name == MEAN else 'Accept (Enter)')
        self.fit_and_draw()

    # ---- fitting
    def read_controls(self):
        """The choices typed in the window, checked; None (with a red message) if something is wrong."""
        try:
            c = {k: float(self.vars[k].get()) for k in CHOICE_KEYS if k not in TEXT_KEYS}
        except ValueError:
            self.message.config(text='Every range (and the H-beta ratio) must be numbers.', foreground='red3')
            return None
        c.update({k: self.vars[k].get() for k in TEXT_KEYS})
        if c['hb_ratio'] <= 0:
            self.message.config(text='The H-beta ratio must be a positive number.', foreground='red3')
            return None
        wave = self.spectra[self.current][0]
        ranges = [('lo', 'hi', 'continuum'), ('o5_lo', 'o5_hi', '[OIII] 5007'), ('o4_lo', 'o4_hi', '[OIII] 4959')]
        if c['hb_mode'] == 'fit':
            ranges.append(('h_lo', 'h_hi', 'narrow H-beta'))
        for lo, hi, what in ranges:
            c[lo], c[hi] = sorted((c[lo], c[hi]))
            if np.sum((wave >= c[lo]) & (wave <= c[hi])) < 5:
                self.message.config(text=f'{what} range {c[lo]:g}-{c[hi]:g} A is too narrow (fewer than 5 pixels).',
                                    foreground='red3')
                return None
        return c

    def on_drag_oiii(self, xmin, xmax):
        line = self.drag_target.get()
        color = 'tab:green' if line == '5007' else 'tab:purple'
        self.mark_range(self.axes[0], xmin, xmax, 'o5' if line == '5007' else 'o4', f'[OIII] {line}', color)

    def on_drag_cont(self, xmin, xmax):
        self.mark_range(self.axes[1], xmin, xmax, '', 'continuum', 'tab:orange')

    def on_drag_hb(self, xmin, xmax):
        self.vars['hb_mode'].set('fit')         # marking a range only makes sense for the fitted narrow H-beta
        self.mark_range(self.axes[2], xmin, xmax, 'h', 'narrow H-beta (fit mode)', 'tab:red')

    def mark_range(self, ax, xmin, xmax, prefix, what, color):
        """Dragging only MARKS a range: exact limits go into the boxes and onto the plot; Refit applies them."""
        if xmax - xmin <= 1:
            return
        key = (prefix + '_' if prefix else '')
        self.vars[key + 'lo'].set(f'{xmin:.1f}')
        self.vars[key + 'hi'].set(f'{xmax:.1f}')
        for artist in self.preview.pop(what, []):
            artist.remove()
        self.preview[what] = [ax.axvspan(xmin, xmax, facecolor='none', edgecolor=color, hatch='//', lw=1.5),
                              ax.text((xmin + xmax) / 2, 0.97, f'{xmin:.1f} - {xmax:.1f} A', color=color,
                                      transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=sw.FONT_SIZE - 1,
                                      fontweight='bold', bbox=dict(facecolor='white', edgecolor=color, alpha=0.9))]
        self.canvas.draw_idle()
        self.message.config(text=f'New {what} range marked: {xmin:.1f} - {xmax:.1f} A. Press Refit to fit with it.',
                            foreground='darkorange3')

    def refit(self):
        c = self.read_controls()
        if c is None:
            return
        if self.current == MEAN:
            self.default = c
        else:
            self.progress[self.current][1] = c
        self.fit_and_draw()

    def fit_and_draw(self):
        c = self.read_controls()
        if c is None:
            return
        try:
            self.result = subtract_night(*self.spectra[self.current], self.p, c)
        except Exception as err:
            self.result = None
            self.message.config(text=f'Fit failed: {err}', foreground='red3')
            return
        self.draw()
        r = self.result
        ratio = r['fit5007']['peak'] / r['fit4959']['peak'] if r['fit4959']['peak'] > 0 else np.inf
        note = f'  Continuum lowered by {r["offset"]:.3g} to keep H-beta positive.' if r['offset'] else ''
        self.message.config(foreground='grey30', text=(
            ('Season mean: set the ranges, then "Use these ranges for all nights".'
             if self.current == MEAN else f'{self.current}: {self.progress[self.current][0]}.')
            + f'  [OIII] 5007/4959 = {ratio:.2f} (atomic: 2.98), sigma = {r["fit5007"]["sigma"]:.1f} A,'
              f'  5007/narrow H-beta = {r["fit5007"]["peak"] / r["hb_height"]:.1f}'
              + (' (FITTED -- at its limit, check it!)' if r.get('at_limit') else
                 ' (fitted)' if r['selh'] is not None else ' (fixed)') + '.' + note))

    # ---- drawing
    def draw(self):
        r, p = self.result, self.p
        w = r['wave']
        self.preview = {}                       # marked-but-not-fitted ranges disappear on redraw
        for ax in self.axes:
            ax.clear()

        ax = self.axes[0]
        s = bt.in_window(w, min(r['o4_lo'], r['o5_lo']) - 25, max(r['o4_hi'], r['o5_hi']) + 25)
        ax.plot(w[s], r['flux_in'][s], color='k', lw=0.8, label='data')
        for sel, line, prof, color, name in ((r['sel5'], r['line5'], r['prof5007'], 'tab:green', '5007'),
                                             (r['sel4'], r['line4'], r['prof4959'], 'tab:purple', '4959')):
            ax.axvspan(w[sel][0], w[sel][-1], color=color, alpha=0.10)
            ax.plot(w[sel], line[sel], ':', color=color, lw=1.2)
            ax.plot(w[sel], (line + prof)[sel], '--', color=color, label=f'{name} fit (dotted: local line)')
        ax.plot(w[s], r['after_oiii'][s], color='tab:blue', lw=0.8, label='[OIII] removed')
        ax.set_title('1. [OIII]: drag to mark a range, then Refit')
        ax.legend()

        ax = self.axes[1]
        ax.plot(w, r['after_oiii'], color='k', lw=0.7, label='[OIII] removed')
        ax.plot(w, r['cont'], '--', color='tab:orange', label=f'{r["model"]} continuum')
        ax.plot(w, r['after_cont'], color='tab:blue', lw=0.7, label='continuum subtracted')
        ax.axvspan(r['lo'], r['hi'], color='tab:orange', alpha=0.12)
        ax.axhline(0, color='grey', lw=0.5)
        ax.set_title('2. continuum: drag to mark the fit range, then Refit')
        ax.legend()

        ax = self.axes[2]
        s = bt.in_window(w, p['hb_1'] - 40, r['o5_hi'] + 20)
        ax.plot(w[s], r['after_cont'][s], color='k', lw=0.8, label='[OIII] + continuum removed')
        if r['selh'] is not None:                                   # fit mode: show its range and the models
            sel = r['selh']
            ax.axvspan(w[sel][0], w[sel][-1], color='tab:red', alpha=0.08)
            ax.plot(w[sel], r['broad'][sel], ':', color='tab:purple', lw=1.2, label='broad model')
            ax.plot(w[sel], (r['broad'] + r['profhb'])[sel], '--', color='tab:orange', lw=1, label='broad + narrow model')
            ax.plot(w[sel], r['profhb'][sel], '--', color='tab:red', label='narrow H-beta (fitted)')
        else:
            ax.plot(w[s], r['profhb'][s], '--', color='tab:red', label=f'narrow H-beta = 5007 / {r["hb_ratio"]:g}')
        ax.plot(w[s], r['final'][s], color='tab:blue', lw=0.8, label='final')
        ax.set_title(f'3. narrow H-beta ({r["hb_mode"]}): drag to mark the fit range, then Refit')
        ax.legend()

        ax = self.axes[3]
        s = bt.in_window(w, p['hb_1'] - 20, p['hb_2'] + 20)
        ax.plot(w[s], r['final'][s], color='tab:blue', lw=0.9)
        ax.axhline(0, color='r', ls=':', lw=1)
        for edge in (p['hb_1'], p['hb_2']):
            ax.axvline(edge, color='orange', ls=':', lw=1)
        ax.set_title('4. final broad H-beta (dotted: zero, H-beta window)')
        for ax in self.axes[2:]:
            ax.set_xlabel('rest wavelength (A)')
        self.fig.suptitle(f'{self.current}   |   [OIII] 5007 {r["o5_lo"]:g}-{r["o5_hi"]:g}, 4959 {r["o4_lo"]:g}-{r["o4_hi"]:g}'
                          f'   |   {r["model"]} continuum {r["lo"]:g}-{r["hi"]:g} A')
        self.canvas.draw_idle()

    # ---- decisions
    def save_progress(self):
        write_progress(self.progress_file, self.default, {n: tuple(v) for n, v in self.progress.items()})

    def accept(self):
        if self.read_controls() is None:        # a box holds something that is not a usable range
            return
        self.refit()                            # so a marked-but-not-fitted range is never saved unfitted
        if self.result is None:
            return
        if self.current == MEAN:
            changed = [n for n in self.nights if self.progress[n][0] == 'pending']
            accepted = [n for n in self.nights if self.progress[n][0] == 'accepted']
            if accepted and messagebox.askyesno(
                    'Accepted nights', f'{len(accepted)} nights are already accepted.\n\nApply these settings to '
                    'them too? They go back to "pending" (their files are rewritten when you accept them again).',
                    default=messagebox.NO):
                changed += accepted
            for n in changed:
                self.progress[n] = ['pending', dict(self.default)]
            self.save_progress()
            self.refresh_list()
            self.message.config(text=f'Ranges used for the {len(changed)} pending nights. Now check each night.',
                                foreground='grey30')
            self.next_pending()
            return
        if self.arg.mcmc:
            self.message.config(text='Running the MCMC for m2/m3 (a few seconds)...', foreground='grey30')
            self.root.update()
        write_night(self.nardir, self.current, self.result, self.arg.mcmc)
        self.fig.savefig(os.path.join(self.nardir, self.current.split('_')[0] + '_sub.pdf'))
        self.progress[self.current][0] = 'accepted'
        self.save_progress()
        self.refresh_list()
        self.next_pending()

    def next_pending(self):
        pending = [n for n in self.nights if self.progress[n][0] != 'accepted']
        if pending:
            later = [n for n in pending if self.current not in self.nights or
                     self.nights.index(n) > self.nights.index(self.current)]
            self.select((later or pending)[0])
        else:
            self.message.config(text='All nights accepted -- press Finish.', foreground='green4')

    def finish(self):
        pending = [n for n in self.nights if self.progress[n][0] != 'accepted']
        if pending:
            messagebox.showinfo('Not finished', f'{len(pending)} nights are not accepted yet '
                                f'(first: {pending[0]}).\nbrains_and_int_hb.py needs every night of the season.')
            return
        if self.arg.mcmc:      # nights accepted before the MCMC switch was turned on have no m2/m3 files yet
            missing = [n for n in self.nights if not os.path.isfile(os.path.join(self.nardir, nar_sub_name(n, 'm2')))]
            for i, n in enumerate(missing, 1):
                self.message.config(text=f'MCMC for m2/m3: night {i} of {len(missing)} ({n})...', foreground='grey30')
                self.root.update()
                write_night(self.nardir, n, subtract_night(*self.spectra[n], self.p, self.progress[n][1]), True)
        write_lists(self.nardir, self.arg.season, self.nights, self.arg.mcmc)
        self.save_progress()
        self.root.destroy()
        print(f'Done: {len(self.nights)} nights written to {self.nardir}\nnext:  python brains_and_int_hb.py')

    def quit(self):
        self.save_progress()
        self.root.destroy()
        print(f'Progress saved in {self.progress_file}; run sub_nar.py again to continue.')


# ================================================================ settings + main

def default_lambda_file(v, object_dir):
    found = sorted(glob.glob(os.path.join(object_dir, v.get('spectra_dir', '.'), '*_lambda.txt')))
    return os.path.relpath(found[0], object_dir) if found else ''


FIELDS = [
    sw.SPECTRA_DIR,
    sw.Field('nar_sub_dir', 'Narrow-line-subtracted folder', 'outdir', 'nar_sub', 'results go in <this>/<season>/'),
    sw.SEASON,
    sw.Field('lambda_file', 'MW extinction file', 'file', default_lambda_file,
             '*_lambda.txt from MW_dust_correction.ipynb (observed wavelength, factor)'),
    sw.Field('cont_model', 'Continuum fit', 'choice', 'linear', 'linear = a*wave + b;  power = c*wave**a',
             options=('linear', 'power')),
    sw.Field('cont_lo', 'Continuum fit from (A, rest)', 'float', 5100, 'starting range; change it in the review window'),
    sw.Field('cont_hi', 'Continuum fit to (A, rest)', 'float', 6300),
    sw.Field('mcmc', 'Also write m2 and m3 (MCMC)', 'bool', 'no',
             'slow: one MCMC per night when you accept it (see Notes below)'),
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        return argparse.Namespace(**sw.ask_settings(
            'sub_nar.py', FIELDS, 'Subtract [OIII], the continuum and narrow H-beta from every night, checking each fit. '
                                  '[OIII] ranges start from `parameters` and are set in the review window.',
            notes=sw.ERROR_METHODS_NOTE))
    parser = argparse.ArgumentParser(description='[OIII] + continuum + narrow H-beta subtraction with a review window. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('spectra_dir', help='folder with the *_combined.txt nights, parameters, flux.lst_season#')
    parser.add_argument('nar_sub_dir', help='output folder; results go in <nar_sub_dir>/<season>/')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('--lambda-file', dest='lambda_file', required=True, help='*_lambda.txt MW extinction file')
    parser.add_argument('--model', dest='cont_model', choices=('linear', 'power'), default='linear')
    parser.add_argument('--range', dest='cont_range', nargs=2, type=float, default=(5100, 6300),
                        help='starting continuum fit range in rest-frame A (default 5100 6300)')
    parser.add_argument('--mcmc', action='store_true', help='also write error methods m2 and m3 (slow MCMC per night)')
    arg = parser.parse_args()
    arg.cont_lo, arg.cont_hi = arg.cont_range
    return arg


def main():
    arg = get_settings()
    p = bt.read_parameters(os.path.join(arg.spectra_dir, 'parameters'))
    nights = bt.night_list(arg.spectra_dir, arg.season)
    print(f'{len(nights)} nights in {arg.season}; extinction file {arg.lambda_file}; z = {p["z"]}')
    ReviewWindow(arg, nights, p).root.mainloop()


if __name__ == '__main__':
    main()
