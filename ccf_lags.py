"""
ccf_lags.py -- H-beta time lags with the ICCF (pyCCF): the whole line, and optionally per velocity bin.

Written Nov 2026 (ADG) for the BRAINS prep pipeline, following the REU notebooks
(spec_lc_pipeline / velocity_bins / velocity_lc_pipeline / velocity_ccf_pipeline).
Uses PYCCF.py (Sun, Grier et al.; the REU's pure-Python copy, unchanged) and the REU's CCF settings:
interpolation step 2 d, mcmode 0 (flux randomization + random subset selection), centroid from
r > 0.8 x peak r, 1-sigma errors from the 15.9 / 84.1 percentiles of the Monte Carlo distributions.

Part 1 -- whole-line lag:
  continuum : the BRAINS continuum file from create_cont_dynmod.py (time flux err)
  line      : integrated H-beta from brains_and_int_hb.py (integrated_<season>_hb.txt_<m#>)

Part 2 -- velocity-resolved lags (optional; slow: one Monte Carlo CCF per bin and scheme):
  1. every night's H-beta profile, built exactly as for BRAINS (brains_and_int_hb.hb_flux_func:
     narrow-line-subtracted spectrum minus the straight line between the con_l / con_r windows),
     rest frame, in the H-beta window hb_1..hb_2
  2. velocity v = c (wave - v0) / v0, with v0 = the narrow-H-beta position fitted by sub_nar.py
     (median over nights of 4861 + [OIII] 5007 shift), or a wavelength you type
  3. bins on the RMS profile of all nights (REU velocity_bins code, verbatim):
       eqwidth -- equal velocity width;   eqflux -- equal integrated RMS flux per bin
     default number of bins = floor(window width in km/s / LSF), LSF = 925 km/s (MAHA)
  4. per night and bin: profile integrated edge-to-edge (Simpson), error sqrt(sum err^2) x pixel width
  5. CCF of every bin light curve against the continuum -> lag vs velocity

Usage (from software/):
  python ccf_lags.py                      <- opens the setup window (settings remembered per object)

Writes, in <ccf folder>/<season>/:
  ccf_whole_line_<m#>.txt / .png             whole-line lag (centroid and peak, with errors), CCF plot
  ccf_whole_line_<m#>_centroids.txt          every Monte Carlo centroid lag (for after_brains/analyze_brains.py)
  velocity_lags_<scheme>_<m#>.txt            per bin: edges (A, km/s), center velocity, lags, peak r, status
  lc_bin<k>_<scheme>_<m#>.txt                bin light curves (time flux err)
  velocity_lags_<m#>.png                     RMS profile with the bins + lag vs velocity for each scheme
All times are JD - 2457000.
"""

import io
import os
import sys
import time
import contextlib
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.integrate import simpson
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import PYCCF as myccf
import brains_tools as bt
import setup_window as sw
from brains_and_int_hb import readspec, hb_flux_func

sw.style_plots()

C_KMS = 299792.458
INTERP = 2.0            # interpolation step in days (REU)
MCMODE = 0              # 0 = flux randomization + random subset selection (REU)
SIGMODE_FRAC = 0.8      # centroid from r > SIGMODE_FRAC x peak r (REU)
PERCLIM = 84.1344746    # 1-sigma percentile (REU)
SIG_RVAL_MIN = 0.4      # bins with a lower peak r are kept but flagged (REU)
LSF_KMS = 925.0         # instrumental resolution FWHM for the default number of bins (REU / MAHA)


# ================================================================ CCF

def run_ccf(tc, fc, ec, tl, fl, el, lag_range, nsim):
    """pyCCF peakcent + xcor_mc, exactly as in the REU notebooks. Returns a dict of results.

    pyCCF's own printout ("Failed centroids: ...") is kept out of the terminal; the number of
    failed simulations is returned as 'nfail' instead. pyCCF reports a peak r of -9999 when the
    CCF has no significant peak; that becomes max_r = nan and no_peak = True.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        (tlag_peak, status_peak, tlag_centroid, status_centroid, ccf_pack,
         max_rval, status_rval, pval) = myccf.peakcent(tc, fc, tl, fl, lag_range[0], lag_range[1], INTERP)
        (tlags_peak, tlags_centroid, nsuccess_peak, nfail_peak, nsuccess_centroid, nfail_centroid,
         *_rest) = myccf.xcor_mc(tc, fc, np.abs(ec), tl, fl, np.abs(el), lag_range[0], lag_range[1], INTERP,
                                 nsim=nsim, mcmode=MCMODE, sigmode=max_rval * SIGMODE_FRAC)
    no_peak = max_rval <= -999
    out = {'max_r': np.nan if no_peak else max_rval, 'no_peak': no_peak, 'nfail': nfail_centroid, 'nsim': nsim,
           'lag': ccf_pack[1], 'r': ccf_pack[0], 'cccd': np.asarray(tlags_centroid), 'ccpd': np.asarray(tlags_peak)}
    for name, dist in (('centroid', out['cccd']), ('peak', out['ccpd'])):
        mid = stats.scoreatpercentile(dist, 50)
        out[name] = mid
        out[name + '_up'] = stats.scoreatpercentile(dist, PERCLIM) - mid
        out[name + '_lo'] = mid - stats.scoreatpercentile(dist, 100 - PERCLIM)
    return out


def lag_text(r):
    rtext = 'no clear peak' if r['no_peak'] else f"peak r = {r['max_r']:.2f}"
    return (f"centroid {r['centroid']:.1f} +{r['centroid_up']:.1f} -{r['centroid_lo']:.1f} d, "
            f"peak {r['peak']:.1f} +{r['peak_up']:.1f} -{r['peak_lo']:.1f} d, {rtext}")


# ================================================================ velocity bins (REU velocity_bins.py, verbatim core)

def cumulative_flux(w, pr):
    """Trapezoidal cumulative integral of pr over w; C[0] = 0."""
    dc = 0.5 * (pr[1:] + pr[:-1]) * np.diff(w)
    return np.concatenate([[0.0], np.cumsum(dc)])


def equal_flux_edges(w, pr, nbins):
    """Edges of nbins bins with equal integrated flux (first crossing of each k/nbins level)."""
    c = cumulative_flux(w, pr)
    total = c[-1]
    if total <= 0.0:
        raise ValueError('non-positive net flux in the line window')
    edges = [w[0]]
    for k in range(1, nbins):
        level = total * k / nbins
        i = int(np.argmax(c >= level))
        edges.append(w[i - 1] + (level - c[i - 1]) * (w[i] - w[i - 1]) / (c[i] - c[i - 1]))
    edges.append(w[-1])
    return np.asarray(edges)


def equal_width_edges(w_lo, w_hi, nbins):
    """Edges of nbins bins of equal velocity width (uniform in wavelength = uniform in velocity)."""
    return np.linspace(w_lo, w_hi, nbins + 1)


def default_nbins(window, lam0):
    """floor(window width in km/s / LSF), at least 2 (REU rule of thumb)."""
    return max(int(C_KMS * (window[1] - window[0]) / lam0 // LSF_KMS), 2)


def to_velocity(wave, lam0):
    return C_KMS * (np.asarray(wave, float) - lam0) / lam0


# ================================================================ profiles and bin light curves

def narrow_hbeta_center(arg, p):
    """Zero velocity from sub_nar.py: median over nights of the narrow-H-beta position, 4861 + [OIII] 5007 shift.

    Each night's fit is rebuilt from sub_nar_progress.txt (same ranges and settings, so the same result);
    sub_nar.py does not need to be run again. Returns (median, standard deviation, number of nights).
    """
    import sub_nar as sn
    nardir = os.path.join(arg.nar_sub_dir, arg.season)
    start = dict(model='linear', lo=5100.0, hi=6300.0, o5_lo=p['oiii_1'], o5_hi=p['oiii_2'],
                 o4_lo=p['oiii4959_l'], o4_hi=p['oiii4959_r'], hb_mode='ratio', hb_ratio=10.0, h_lo=p['hb_1'], h_hi=p['hb_2'])
    progress = sn.read_progress(os.path.join(nardir, 'sub_nar_progress.txt'), start)
    centers = []
    for night in bt.night_list(arg.spectra_dir, arg.season):
        if night not in progress:
            continue
        w, f, e = sn.read_night(os.path.join(arg.spectra_dir, night), arg.lambda_file, p['z'])
        r = sn.subtract_night(w, f, e, p, progress[night][1])
        centers.append(4861 + r['fit5007']['shift'])
    if not centers:
        sys.exit(f'No sub_nar_progress.txt fits found in {nardir}; run sub_nar.py first or type a zero-velocity wavelength.')
    return float(np.median(centers)), float(np.std(centers)), len(centers)


def night_profiles(arg, p):
    """Every night's H-beta profile, exactly as written for BRAINS: times, rest wave, flux[n, pix], err[n, pix]."""
    season, em = arg.season, arg.ccf_em
    nardir = os.path.join(arg.nar_sub_dir, season)
    names1 = bt.night_list(arg.spectra_dir, season)
    names2 = np.loadtxt(os.path.join(nardir, f'nar_sub_combined.txt_{season}_{em}'), dtype=str, ndmin=1)
    times, flux, err, wave = [], [], [], None
    for n1, n2 in zip(names1, names2):
        jd, w, f, e, syserr = readspec(os.path.join(arg.spectra_dir, n1), os.path.join(nardir, n2))
        _, fhb, efhb, w_rest, _, _ = hb_flux_func(w, f, e, syserr, p, n1, None)
        times.append(jd - 2457000)
        flux.append(fhb)
        err.append(efhb)
        wave = w_rest
    return np.array(times), wave, np.array(flux), np.array(err)


def bin_light_curves(wave, flux, err, edges):
    """Integrate every night's profile in every bin (REU velocity_lc_pipeline method). Returns flux, err [night, bin]."""
    nb = len(edges) - 1
    dwave = np.median(np.diff(wave))
    f_out, e_out = np.empty((len(flux), nb)), np.empty((len(flux), nb))
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        inside = (wave > lo) & (wave < hi)
        in_bin = (wave >= lo) & ((wave <= hi) if k == nb - 1 else (wave < hi))   # no pixel counted twice
        grid = np.concatenate(([lo], wave[inside], [hi]))
        for i in range(len(flux)):
            vals = np.concatenate(([np.interp(lo, wave, flux[i])], flux[i][inside], [np.interp(hi, wave, flux[i])]))
            f_out[i, k] = simpson(vals, x=grid)
            e_out[i, k] = np.sqrt(np.sum(err[i][in_bin]**2)) * dwave
    return f_out, e_out


# ================================================================ plots

def plot_whole_line(tc, fc, ec, tl, fl, el, r, title, png):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [2.2, 1.3, 1]})
    ax = axes[0]
    ax.errorbar(tc, fc / np.mean(fc), yerr=ec / np.mean(fc), fmt='.', color='k', ms=3, label='continuum')
    ax.errorbar(tl, fl / np.mean(fl), yerr=el / np.mean(fl), fmt='o', color='tab:red', ms=4, label='H-beta')
    ax.set_xlabel('JD - 2457000')
    ax.set_ylabel('flux / mean')
    ax.legend()
    ax = axes[1]
    ax.plot(r['lag'], r['r'], color='k')
    ax.axvline(r['centroid'], color='tab:red', ls='--', label=f"centroid {r['centroid']:.1f} d")
    ax.set_xlabel('lag (days)')
    ax.set_ylabel('r')
    ax.legend()
    ax = axes[2]
    ax.hist(r['cccd'], bins=40, color='tab:red', alpha=0.6, label='centroid (CCCD)')
    ax.hist(r['ccpd'], bins=40, histtype='step', color='k', label='peak (CCPD)')
    ax.set_xlabel('lag (days)')
    ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    return fig


def plot_velocity(wave, rms, lam0, schemes, whole, title, png):
    fig, axes = plt.subplots(1 + len(schemes), 1, figsize=(11, 3.2 * (1 + len(schemes))), sharex=True)
    v = to_velocity(wave, lam0)
    ax = axes[0]
    ax.plot(v, rms, color='k')
    ax.set_ylabel('RMS profile')
    for (scheme, res), color in zip(schemes.items(), ('tab:blue', 'tab:orange')):
        for e in to_velocity(res['edges'], lam0):
            ax.axvline(e, color=color, ls=':', lw=1)
    ax.set_title('RMS H-beta profile with the bin edges (blue: equal width, orange: equal flux)')
    for ax, (scheme, res) in zip(axes[1:], schemes.items()):
        ax.axhspan(whole['centroid'] - whole['centroid_lo'], whole['centroid'] + whole['centroid_up'],
                   color='grey', alpha=0.25, label=f"whole line {whole['centroid']:.1f} d")
        good = np.nan_to_num(res['max_r'], nan=-1) >= SIG_RVAL_MIN
        vl, vh = to_velocity(res['edges'][:-1], lam0), to_velocity(res['edges'][1:], lam0)
        for sel, mfc, lab in ((good, None, 'centroid lag'), (~good, 'white', f'no clear peak or r < {SIG_RVAL_MIN}')):
            if sel.any():
                ax.errorbar(res['vcen'][sel], res['lag'][sel], yerr=[res['lag_lo'][sel], res['lag_up'][sel]],
                            xerr=[res['vcen'][sel] - vl[sel], vh[sel] - res['vcen'][sel]],
                            fmt='o', color='tab:red', mfc=mfc, capsize=2, label=lab)
        ax.set_ylabel('lag (days)')
        ax.set_title({'eqwidth': 'equal velocity width bins', 'eqflux': 'equal RMS flux bins'}[scheme])
        ax.legend(fontsize=sw.FONT_SIZE - 3)
    axes[-1].set_xlabel('velocity (km/s)')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    return fig


# ================================================================ settings + main

def default_cont_file(v, object_dir):
    s = v['season']
    return os.path.join(v.get('brains_dir', 'brains'), s, f'cont_dynmod_from_all_season_{s}_time_delay_checked.txt')


def default_lag(index):
    """Lag-range limit from ccf_bin1 / ccf_bin2 in the object's parameters file."""
    def f(v, object_dir):
        p = bt.read_parameters(os.path.join(object_dir, v.get('spectra_dir', '.'), 'parameters'))
        return f"{p[('ccf_bin1', 'ccf_bin2')[index]]:g}"
    return f


FIELDS = [
    sw.SPECTRA_DIR, sw.NAR_SUB_DIR, sw.BRAINS_DIR, sw.INTEGRATED_DIR, sw.SEASON,
    sw.Field('ccf_dir', 'CCF results folder', 'outdir', 'ccf', 'results go in <this>/<season>/'),
    sw.Field('ccf_cont_file', 'Continuum light curve', 'file', default_cont_file, 'default: the BRAINS continuum file'),
    sw.Field('ccf_em', 'H-beta error method', 'choice', 'm0', 'm2 / m3 only if sub_nar.py made them (see Notes)',
             options=('m0', 'm1', 'm2', 'm3', 'm4')),
    sw.Field('lag_lo', 'Lag range from (days)', 'float', default_lag(0), 'default: ccf_bin1 in parameters'),
    sw.Field('lag_hi', 'Lag range to (days)', 'float', default_lag(1), 'default: ccf_bin2 in parameters'),
    sw.Field('nsim', 'Monte Carlo simulations', 'int', 2000, 'REU value for TON1187'),
    sw.Field('do_velocity', 'Velocity-resolved lags too', 'bool', 'yes', 'slow: one Monte Carlo CCF per bin'),
    sw.Field('vel_scheme', 'Velocity bins', 'choice', 'both', 'equal velocity width, equal RMS flux, or both',
             options=('both', 'eqwidth', 'eqflux')),
    sw.Field('nbins', 'Number of bins (0 = automatic)', 'int', 0, 'automatic = window width / 925 km/s'),
    sw.Field('v0_wave', 'Zero velocity (A, rest)', 'float', 0, '0 = narrow H-beta position from sub_nar.py; or type a wavelength'),
    sw.Field('lambda_file', 'MW extinction file', 'file', lambda v, o: v.get('lambda_file', ''),
             'same file as sub_nar.py (needed to rebuild its narrow-H-beta fits)'),
]


def get_settings():
    if len(sys.argv) > 1:
        sys.exit('ccf_lags.py has no command-line options yet; run it with no arguments to get the setup window.')
    return argparse.Namespace(**sw.ask_settings(
        'ccf_lags.py', FIELDS, 'H-beta lags with pyCCF: the whole line, and (optionally) per velocity bin.',
        notes=sw.ERROR_METHODS_NOTE))


def main():
    arg = get_settings()
    p = bt.read_parameters(os.path.join(arg.spectra_dir, 'parameters'))
    out = os.path.join(arg.ccf_dir, arg.season)
    os.makedirs(out, exist_ok=True)
    lag_range = sorted((arg.lag_lo, arg.lag_hi))
    em, season = arg.ccf_em, arg.season

    tc, fc, ec = bt.read_columns(arg.ccf_cont_file)
    tl, fl, el = bt.read_columns(os.path.join(arg.integrated_dir, season, f'integrated_{season}_hb.txt_{em}'), delimiter=',')
    if lag_range[1] - lag_range[0] >= tc.max() - tc.min():
        print(f'WARNING: lag range {lag_range} is not much shorter than the continuum baseline ({tc.max() - tc.min():.0f} d).')

    print(f'\n=== whole-line CCF ({len(tc)} continuum points, {len(tl)} H-beta nights, lags {lag_range}, nsim {arg.nsim}) ===')
    t0 = time.time()
    whole = run_ccf(tc, fc, ec, tl, fl, el, lag_range, arg.nsim)
    print(f"whole line: {lag_text(whole)}, {whole['nfail']}/{arg.nsim} simulations failed   ({time.time() - t0:.0f} s)")
    with open(os.path.join(out, f'ccf_whole_line_{em}.txt'), 'w') as fh:
        fh.write(f'# whole-line H-beta lag, {season}, errors {em}, lag range {lag_range}, nsim {arg.nsim}, interp {INTERP} d\n')
        fh.write(f'# continuum: {arg.ccf_cont_file}\n')
        fh.write(f"centroid {whole['centroid']:.3f} {whole['centroid_lo']:.3f} {whole['centroid_up']:.3f}\n")
        fh.write(f"peak     {whole['peak']:.3f} {whole['peak_lo']:.3f} {whole['peak_up']:.3f}\n")
        fh.write(f"max_r    {whole['max_r']:.4f}   (nan = no clear peak)\n")
    np.savetxt(os.path.join(out, f'ccf_whole_line_{em}_centroids.txt'), whole['cccd'], fmt='%.4f',
               header=f'{season} whole-line CCF centroid lags from the {arg.nsim} Monte Carlo runs '
                      f'(observed frame, days); used by after_brains/analyze_brains.py for the CCF mass')
    plot_whole_line(tc, fc, ec, tl, fl, el, whole, f'{season} whole-line H-beta: {lag_text(whole)}',
                    os.path.join(out, f'ccf_whole_line_{em}.png'))

    if arg.do_velocity:
        print('\n=== velocity-resolved lags ===')
        times, wave, prof, perr = night_profiles(arg, p)
        if not arg.v0_wave:
            arg.v0_wave, v0_scatter, n0 = narrow_hbeta_center(arg, p)
            print(f'zero velocity = narrow H-beta from sub_nar.py: {arg.v0_wave:.2f} A rest '
                  f'(median of {n0} nights, scatter {v0_scatter:.2f} A = {C_KMS * v0_scatter / arg.v0_wave:.0f} km/s)')
        rms = np.std(prof, axis=0, ddof=1)
        nbins = arg.nbins or default_nbins((wave[0], wave[-1]), arg.v0_wave)
        schemes = ('eqwidth', 'eqflux') if arg.vel_scheme == 'both' else (arg.vel_scheme,)
        print(f'{len(times)} nights, H-beta window {wave[0]:.0f}-{wave[-1]:.0f} A, {nbins} bins, schemes {", ".join(schemes)}')
        results = {}
        for scheme in schemes:
            edges = equal_width_edges(wave[0], wave[-1], nbins) if scheme == 'eqwidth' else equal_flux_edges(wave, rms, nbins)
            bf, be = bin_light_curves(wave, prof, perr, edges)
            res = {'edges': edges, 'lag': np.full(nbins, np.nan), 'lag_lo': np.full(nbins, np.nan),
                   'lag_up': np.full(nbins, np.nan), 'max_r': np.full(nbins, np.nan), 'vcen': np.empty(nbins),
                   'status': [''] * nbins}
            for k in range(nbins):
                lo, hi = edges[k], edges[k + 1]
                sel = (wave >= lo) & (wave <= hi)
                res['vcen'][k] = to_velocity(np.average(wave[sel], weights=np.clip(rms[sel], 1e-30, None)), arg.v0_wave)
                bt.write_columns(os.path.join(out, f'lc_bin{k + 1:02d}_{scheme}_{em}.txt'), times, bf[:, k], be[:, k],
                                 header=f'# {season} H-beta bin {k + 1}/{nbins} ({scheme}) {lo:.2f}-{hi:.2f} A rest: time flux err')
                t0 = time.time()
                nfail = 0
                try:
                    r = run_ccf(tc, fc, ec, times, bf[:, k], be[:, k], lag_range, arg.nsim)
                    res['lag'][k], res['lag_lo'][k], res['lag_up'][k] = r['centroid'], r['centroid_lo'], r['centroid_up']
                    res['max_r'][k], nfail = r['max_r'], r['nfail']
                    res['status'][k] = ('NO_PEAK' if r['no_peak'] else 'OK' if r['max_r'] >= SIG_RVAL_MIN else 'LOW_R')
                except Exception as err:
                    res['status'][k] = f'FAILED: {err}'
                rtext = 'no clear peak' if np.isnan(res['max_r'][k]) else f"r {res['max_r'][k]:.2f}"
                print(f"  {scheme} bin {k + 1}/{nbins}  {to_velocity(lo, arg.v0_wave):+6.0f} to {to_velocity(hi, arg.v0_wave):+6.0f} km/s: "
                      f"lag {res['lag'][k]:6.1f} (-{res['lag_lo'][k]:.1f} +{res['lag_up'][k]:.1f}) d, {rtext}, "
                      f"{res['status'][k]}, {nfail}/{arg.nsim} simulations failed   ({time.time() - t0:.0f} s)")
            with open(os.path.join(out, f'velocity_lags_{scheme}_{em}.txt'), 'w') as fh:
                fh.write(f'# {season} velocity-resolved H-beta lags ({scheme}), errors {em}, v0 {arg.v0_wave:.2f} A, '
                         f'lag range {lag_range}, nsim {arg.nsim}\n')
                fh.write('# bin  lo_A  hi_A  v_lo  v_hi  v_cen  lag_centroid  err_lo  err_up  peak_r  status\n')
                for k in range(nbins):
                    lo, hi = edges[k], edges[k + 1]
                    fh.write(f"{k + 1:3d} {lo:9.2f} {hi:9.2f} {to_velocity(lo, arg.v0_wave):7.0f} {to_velocity(hi, arg.v0_wave):7.0f} "
                             f"{res['vcen'][k]:7.0f} {res['lag'][k]:8.2f} {res['lag_lo'][k]:7.2f} {res['lag_up'][k]:7.2f} "
                             f"{res['max_r'][k]:6.3f}  {res['status'][k]}\n")
            results[scheme] = res
        plot_velocity(wave, rms, arg.v0_wave, results, whole, f'{season} velocity-resolved H-beta lags ({em})',
                      os.path.join(out, f'velocity_lags_{em}.png'))

    print(f'\nResults in {out}')
    plt.show()


if __name__ == '__main__':
    main()
