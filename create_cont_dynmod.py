"""
create_cont_dynmod.py -- make the BRAINS continuum file from a PyCALI-intercalibrated light curve.

Originally by Aidan Ferguson (2024), following Yan-Rong Li's advice to only give BRAINS
continuum data from about one time delay before the first H-beta night onward.
Rewritten Oct 2026 (ADG): one function instead of four copies, no day-by-day while loop,
window anchored on the first/last H-beta night from flux.lst_season#.

The window:
  start = first H-beta night - factor * lag          (factor = 1.4 by default)
  end   = last H-beta night + pad                    (pad = 2 days by default)
"Checked" version: if fewer than lag/3 separate days inside the window have data, the start
is moved further back, one day at a time, until lag/3 days with data are included.

Usage (from software/):
  python create_cont_dynmod.py             <- opens the setup window (settings remembered per object)
  python create_cont_dynmod.py ../TON1187/pycali/season2/pycali_results/season2_cont_combined_final.txt_cali \
                               ../TON1187/flux.lst_season2 ../TON1187/brains/ season2 --lag 40

Writes (in the output folder; 3 columns: time  flux  err, time = JD - 2457000):
  cont_dynmod_from_all_season_<season>_time_delay_checked.txt     <- the one to give BRAINS
  cont_dynmod_from_all_season_<season>_unchecked_time_delay.txt   (window without the data-count check)
  cont_dynmod_with_surveys_<season>.txt                           (the whole calibrated file, no window)
  create_cont_dynmod_<season>.log, create_cont_dynmod_<season>.png
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import brains_tools as bt
import setup_window as sw

sw.style_plots()


def cali_file_problem(path):
    """Error message if `path` is not PyCALI's intercalibrated result, else None.

    PyCALI's INPUT (from grab_data.py) has '# CODE N' lines and 3 columns;
    its result (*_cali) has no '#' lines and 4 columns: time flux err code.
    """
    with open(path) as fh:
        lines = [line.split() for line in fh if line.strip()]
    if not lines or any(l[0].startswith('#') for l in lines) or len(lines[0]) != 4:
        return ('this looks like PyCALI\'s INPUT file (from grab_data.py), not its result -- run run_pycali.py '
                'first and use the *_final.txt_cali file in pycali/<season>/pycali_results/')
    return None


def read_cali(path):
    """Time (JD-2457000), flux, err from a PyCALI *_cali file, sorted by time."""
    problem = cali_file_problem(path)
    if problem:
        sys.exit(f'{path}\n{problem}')
    t, f, e = np.loadtxt(path, usecols=(0, 1, 2), unpack=True)
    t = bt.to_reduced_jd(t)
    order = np.argsort(t)
    return t[order], f[order], e[order]


def read_line_epochs(flux_lst):
    """Times (JD-2457000) of the H-beta nights listed in flux.lst_season#."""
    return bt.to_reduced_jd(np.loadtxt(flux_lst, skiprows=1, usecols=1, ndmin=1))


def days_with_data(t, first_night):
    """Sorted list of k = 0, 1, 2, ... such that the day (first_night-k-1, first_night-k) has data.

    Same day boxes as the original while loop, which stepped back one day at a time.
    """
    before = t[t < first_night]
    return np.unique(np.floor(first_night - before).astype(int))


def window_start(t, first_night, lag, factor, log):
    """Start time of the checked window (see module docstring)."""
    unchecked = first_night - factor * lag
    need = int(np.ceil(lag / 3))
    k = days_with_data(t, first_night)
    inside = np.sum(k < factor * lag)
    bt.say(f'{inside} days with data in the {factor * lag:.1f} days before the first H-beta night '
           f'(want at least {need}).', log)

    if inside >= need:
        return unchecked
    if len(k) < need:
        bt.say(f'WARNING: only {len(k)} days with data before the first H-beta night in the whole file. '
               'Using everything; consider finding more ZTF data.', log)
        return t[0] - 1
    start = first_night - (k[need - 1] + 1)
    bt.say(f'Not enough data, so the window was extended {unchecked - start:.1f} days further back '
           f'(starts at {start:.2f} instead of {unchecked:.2f}).', log)
    return start


def write_cont(path, t, f, e, keep):
    """Write the 3-column BRAINS continuum file for the rows in `keep`."""
    bt.write_columns(path, t[keep], f[keep], e[keep])


def plot_window(t, f, e, nights, start, unchecked, end, title, png):
    """Continuum with the chosen window and the H-beta nights marked."""
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    ax.errorbar(t, f, yerr=e, fmt='.', color='0.6', ms=3, label='all calibrated data')
    keep = (t > start) & (t < end)
    ax.errorbar(t[keep], f[keep], yerr=e[keep], fmt='.', color='k', ms=4, label='given to BRAINS')
    for n in nights:
        ax.axvline(n, color='tab:red', lw=0.5, alpha=0.5)
    ax.axvspan(start, end, color='tab:blue', alpha=0.08, label='checked window')
    ax.axvline(unchecked, color='tab:blue', ls='--', lw=1, label='first night - factor x lag')
    ax.set_xlim(start - 30, end + 10)
    ax.set_xlabel('JD - 2457000')
    ax.set_ylabel('flux')
    ax.set_title(title + '   (red lines = H-beta nights)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.show()


def default_cali_file(v, object_dir):
    season = v['season']
    return os.path.join(v.get('pycali_dir', 'pycali'), season, 'pycali_results', f'{season}_cont_combined_final.txt_cali')


def default_flux_lst(v, object_dir):
    return os.path.join(v.get('spectra_dir', '.'), 'flux.lst_' + v['season'])


# boxes in the setup window (used when the script is run with no arguments)
FIELDS = [
    sw.SEASON,
    sw.Field('cali_file', 'PyCALI result (*_cali)', 'file', default_cali_file, 'the file run_pycali.py says to use',
             check=cali_file_problem),
    sw.Field('flux_lst', 'flux.lst for this season', 'file', default_flux_lst, 'gives the H-beta night times'),
    sw.BRAINS_DIR,
    sw.LAG,
    sw.Field('brains_window_factor', 'Window start (number of lags)', 'float', 1.4,
             'how many LAGS (not days) before the first night the continuum starts: '
             '1.4 x 40-day lag = 56 days'),
    sw.PAD,
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        return argparse.Namespace(**sw.ask_settings(
            'create_cont_dynmod.py', FIELDS, 'Cut the PyCALI light curve into the BRAINS continuum file.'))
    parser = argparse.ArgumentParser(description='Create the BRAINS continuum file from PyCALI output. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('cali_file', help='PyCALI *_cali file (the one run_pycali.py says to use)')
    parser.add_argument('flux_lst', help='flux.lst_season# (gives the H-beta night times)')
    parser.add_argument('brains_dir', help='folder that holds the brains season folders (probably "brains")')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('--lag', type=float, required=True, help='approximate H-beta lag in days (e.g. CCF lag)')
    parser.add_argument('--factor', dest='brains_window_factor', type=float, default=1.4,
                        help='window starts factor*lag before the first night (default 1.4)')
    parser.add_argument('--pad', type=float, default=2, help='days kept after the last night (default 2)')
    return parser.parse_args()


def main():
    arg = get_settings()
    out = os.path.join(arg.brains_dir, arg.season, '')
    os.makedirs(out, exist_ok=True)
    t, f, e = read_cali(arg.cali_file)
    nights = read_line_epochs(arg.flux_lst)
    first, last = nights.min(), nights.max()
    end = last + arg.pad

    with open(f'{out}create_cont_dynmod_{arg.season}.log', 'w') as log:
        bt.say(f'{arg.cali_file}: {len(t)} points, {t[0]:.2f} to {t[-1]:.2f}', log)
        bt.say(f'H-beta nights: {len(nights)}, {first:.2f} to {last:.2f};  lag = {arg.lag} d', log)

        unchecked = first - arg.brains_window_factor * arg.lag
        start = window_start(t, first, arg.lag, arg.brains_window_factor, log)

        files = {
            f'cont_dynmod_from_all_season_{arg.season}_unchecked_time_delay.txt': (t > unchecked) & (t < end),
            f'cont_dynmod_from_all_season_{arg.season}_time_delay_checked.txt': (t > start) & (t < end),
            f'cont_dynmod_with_surveys_{arg.season}.txt': np.ones(len(t), dtype=bool),
        }
        for name, keep in files.items():
            write_cont(out + name, t, f, e, keep)
            bt.say(f'wrote {out + name}  ({np.sum(keep)} points)', log)

    plot_window(t, f, e, nights, start, unchecked, end, f'{arg.season} BRAINS continuum',
                f'{out}create_cont_dynmod_{arg.season}.png')


if __name__ == '__main__':
    main()
