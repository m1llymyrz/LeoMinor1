"""
run_pycali.py -- intercalibrate one continuum file with PyCALI, then optionally drop outliers and rerun.

Replaces pycali_do.py + redo_pycali_do.py (Aidan Ferguson, 2024), which ran PyCALI, then ran it
again in a second script to remove outliers. Same PyCALI settings as before, set once below.
Rewritten Oct 2026 (ADG). The PyCALI package itself is not modified.

Pass 1 : PyCALI on the input file.
         After each pass, Yan-Rong's own plot_for_cali.py (from your PyCALI folder, unchanged) is run as
         'python plot_for_cali.py param.txt' in the results folder: PyCALI_results.pdf and its simple plot.
         run_pycali.py writes that param.txt with the run's settings. Only ONE results PDF is opened, at
         the end: pass 2's if you removed outliers, otherwise pass 1's.
Then   : count points more than `dev` sigma from the reconstruction (default 3); if there are any,
         PyCALI's own pycali.remove_outliers(doplot=True) (PyCALI 0.2.3; plot added to PyCALI by
         Marcin Marculewicz, Mar 2026) writes <name>_new.txt and <name>_outliers.pdf -- outliers as red
         stars -- which opens in a plot window; a second later a pop-up asks whether to remove them; if yes,
Pass 2 : PyCALI runs again on <name>_new.txt.

Usage (from software/):
  python run_pycali.py                     <- opens the setup window (settings remembered per object)
  python run_pycali.py ../TON1187/pycali/season2/season2_cont_combined.txt

Input: a PyCALI-format file (from grab_data.py): blocks of  '# CODE N'  followed by N rows of  time flux err.

Writes, in <input folder>/pycali_results/:
  pass1/   copy of the input, *_cali, *_recon, *_sort, data/, PyCALI_results.pdf (+ *_new.txt if outliers removed)
  pass2/   (only if outliers were removed) the same for <name>_new.txt
  <name>_final.txt_cali   <- the calibrated light curve you accepted; give this to create_cont_dynmod.py
"""

import os
import sys
import shutil
import subprocess
import argparse
import tkinter as tk
from tkinter import messagebox
import numpy as np
import matplotlib
matplotlib.use('TkAgg')   # PyCALI's outlier plot opens in a window (it also saves <name>_outliers.pdf itself)
import matplotlib.pyplot as plt
import pycali
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import setup_window as sw

# Yan-Rong's plotting script in the PyCALI GitHub folder (research/software/PyCALI on the original machine)
DEFAULT_PLOT_SCRIPT = os.path.expanduser('~/research/software/PyCALI/plot_for_cali.py')

# PyCALI settings: the same as pycali_do.py (Aidan) and the summer 2026 REU runs (mrk79.py, mrk876/cali.py).
# Note (Nov 2026): fitting an extra error instead (fixed_syserr=False) makes the reconstruction too
# smooth. The 1-day tau seen in October came from un-averaged ZTF points; with ZTF converted by
# pycali.convert_ztf (nightly averages, in grab_data.py) these settings give tau ~ 100 d for TON1187
# and the usual "bubbles": the reconstruction's uncertainty widening in gaps between data points.
SETTINGS = dict(
    ptol=0.1,
    scale_range_low=0.5, scale_range_up=2.0,
    shift_range_low=-1.0, shift_range_up=1.0,
    syserr_range_low=0.0, syserr_range_up=0.2,
    errscale_range_low=0.5, errscale_range_up=2.0,
    sigma_range_low=1.0e-4, sigma_range_up=1.0,
    tau_range_low=1.0, tau_range_up=1.0e4,
    fixed_scale=False, fixed_shift=False,
    fixed_syserr=True, fixed_error_scale=True,
    fixed_codes=[], fixed_scalecodes=[],
    flag_norm=True,
)


def run_pass(cont_file, workdir, nmcmc, plot_script):
    """Copy cont_file into workdir, run PyCALI there, then Yan-Rong's plot_for_cali.py. Returns the copy's path.

    PyCALI writes data/ and *_cali, *_recon, *_sort into workdir, so every output of a pass stays together.
    """
    os.makedirs(workdir, exist_ok=True)
    local = os.path.join(workdir, os.path.basename(cont_file))
    shutil.copy(cont_file, local)

    here = os.getcwd()
    os.chdir(workdir)
    try:
        cfg = pycali.Config()
        cfg.setup(fcont=os.path.basename(local), nmcmc=nmcmc, **SETTINGS)
        cfg.print_cfg()
        cali = pycali.Cali(cfg)
        cali.mcmc()
        cali.get_best_params()
        cali.output()
        cali.recon()
    finally:
        os.chdir(here)
    plot_with_yanrong_script(workdir, os.path.basename(local), nmcmc, plot_script)
    return local


def write_param_txt(workdir, fcont, nmcmc):
    """param.txt in PyCALI's own format, with the settings this run used (plot_for_cali.py reads it)."""
    s = SETTINGS
    keys = dict(FileCont=fcont, NMCMC=nmcmc, PTol=s['ptol'],
                FixedScale=int(s['fixed_scale']), FixedShift=int(s['fixed_shift']),
                FixedSyserr=int(s['fixed_syserr']), FixedErrorScale=int(s['fixed_error_scale']),
                ScaleRangeLow=s['scale_range_low'], ScaleRangeUp=s['scale_range_up'],
                ShiftRangeLow=s['shift_range_low'], ShiftRangeUp=s['shift_range_up'],
                SyserrRangeLow=s['syserr_range_low'], SyserrRangeUp=s['syserr_range_up'],
                ErrscaleRangeLow=s['errscale_range_low'], ErrscaleRangeUp=s['errscale_range_up'],
                SigmaRangeLow=s['sigma_range_low'], SigmaRangeUp=s['sigma_range_up'],
                TauRangeLow=s['tau_range_low'], TauRangeUp=s['tau_range_up'])
    with open(os.path.join(workdir, 'param.txt'), 'w') as fh:
        fh.write('# written by run_pycali.py: the settings of this PyCALI run, for plot_for_cali.py\n')
        fh.writelines(f'{k:18s} {v}\n' for k, v in keys.items())


def plot_with_yanrong_script(workdir, fcont, nmcmc, plot_script):
    """Run Yan-Rong's plot_for_cali.py, unchanged, the way its header says:
    'python plot_for_cali.py param.txt', in the folder that holds data/ and the *_cali files.
    It writes PyCALI_results.pdf and shows its simple plot. (main() opens ONE results PDF at the very end:
    pass 2's if outliers were removed, otherwise pass 1's.)
    """
    write_param_txt(workdir, fcont, nmcmc)
    print(f'\nPlotting with {plot_script} -- close its plot window to continue.')
    done = subprocess.run([sys.executable, os.path.abspath(plot_script), 'param.txt'], cwd=workdir)
    if done.returncode != 0:
        print(f'(plot_for_cali.py stopped with an error; the PyCALI results themselves are fine)')


def find_outliers(cont_file, dev):
    """Boolean array (one per calibrated point): True where |data - reconstruction| > dev sigma.

    Same test as pycali.remove_outliers, so the count matches what it would remove.
    """
    t, f = np.loadtxt(cont_file + '_cali', usecols=(0, 1), unpack=True)
    rt, rf, re = np.loadtxt(cont_file + '_recon', usecols=(0, 1, 2), unpack=True)
    res = (f - np.interp(t, rt, rf)) / np.interp(t, rt, re)
    return np.abs(res) > dev


def open_pdf(path):
    """Open a PDF in the computer's PDF viewer (Windows viewer under WSL), without waiting for it."""
    try:
        if shutil.which('explorer.exe') and shutil.which('wslpath'):        # WSL: use the Windows viewer
            win = subprocess.run(['wslpath', '-w', path], capture_output=True, text=True).stdout.strip()
            subprocess.Popen(['explorer.exe', win])
        else:
            subprocess.Popen(['xdg-open', path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        print(f'(could not open {path} -- open it by hand)')




def default_cont_file(v, object_dir):
    season = v['season']
    return os.path.join(v.get('pycali_dir', 'pycali'), season, f'{season}_cont_combined.txt')


# boxes in the setup window (used when the script is run with no arguments)
FIELDS = [
    sw.SEASON,
    sw.Field('cont_file', 'PyCALI input file', 'file', default_cont_file, 'written by grab_data.py'),
    sw.Field('dev', 'Outlier threshold (sigma)', 'float', 3, 'points further than this from the fit are flagged'),
    sw.Field('nmcmc', 'PyCALI MCMC steps', 'int', 10000, 'fewer than ~5000 may stop with "too few samples"'),
    sw.Field('pycali_plot_script', "Yan-Rong's plot_for_cali.py", 'file', DEFAULT_PLOT_SCRIPT,
             'from your PyCALI folder (GitHub copy); run unchanged for the plots'),
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        return argparse.Namespace(**sw.ask_settings(
            'run_pycali.py', FIELDS, 'Intercalibrate WIRO + ZTF with PyCALI, with an optional outlier pass.'))
    parser = argparse.ArgumentParser(description='Intercalibrate a continuum file with PyCALI (optional outlier pass). '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('cont_file', help='PyCALI-format continuum file, e.g. ../TON1187/pycali/season2/season2_cont_combined.txt')
    parser.add_argument('--dev', type=float, default=3, help='outlier threshold in sigma (default 3)')
    parser.add_argument('--nmcmc', type=int, default=10000, help='PyCALI MCMC steps (default 10000)')
    parser.add_argument('--plot-script', dest='pycali_plot_script', default=DEFAULT_PLOT_SCRIPT,
                        help="Yan-Rong's plot_for_cali.py from your PyCALI folder")
    return parser.parse_args()


def ask_remove_outliers(n, total, dev):
    """Pop-up: remove the flagged points and run PyCALI again?

    Asked from the outlier plot's own window when it is open, so the plot stays on screen (and can still
    be zoomed/moved) while you answer.
    """
    question = (f'{n} of {total} points are more than {dev} sigma from the reconstruction.\n\n'
                'Remove them and run PyCALI again?')
    if plt.get_fignums():
        window = plt.gcf().canvas.manager.window
        sw.style_window(window)
        return messagebox.askyesno('PyCALI outliers', question, default=messagebox.NO, parent=window)
    root = tk.Tk()
    sw.style_window(root)
    root.withdraw()
    answer = messagebox.askyesno('PyCALI outliers', question, default=messagebox.NO)
    root.destroy()
    return answer


def main():
    arg = get_settings()
    cont = os.path.abspath(arg.cont_file)
    results = os.path.join(os.path.dirname(cont), 'pycali_results')
    stem = os.path.splitext(os.path.basename(cont))[0]

    print('\n=== Pass 1 ===')
    final = run_pass(cont, os.path.join(results, 'pass1'), arg.nmcmc, arg.pycali_plot_script)
    outliers = find_outliers(final, arg.dev)
    print(f'\n{outliers.sum()} of {len(outliers)} points are more than {arg.dev} sigma from the reconstruction.')

    remove = False
    if outliers.any():
        # PyCALI's own function, unchanged: writes <stem>_new.txt (outliers removed) and <stem>_outliers.pdf,
        # then plt.show(). Interactive mode makes that show() return at once, so the question can come up
        # while the plot window stays open.
        plt.ion()
        pycali.remove_outliers(final, dev=arg.dev, doplot=True)
        print(f'Outlier plot also saved as {os.path.join(os.path.dirname(final), stem + "_outliers.pdf")}')
        plt.pause(1.0)                       # let the plot window come up before the question
        remove = ask_remove_outliers(outliers.sum(), len(outliers), arg.dev)
        plt.close('all')
        plt.ioff()
    if remove:
        new = os.path.join(os.path.dirname(final), stem + '_new.txt')
        print('\n=== Pass 2 (outliers removed) ===')
        final = run_pass(new, os.path.join(results, 'pass2'), arg.nmcmc, arg.pycali_plot_script)
        print(f'{find_outliers(final, arg.dev).sum()} points beyond {arg.dev} sigma after pass 2.')

    # open only the results PDF of the pass you keep (pass 2 if outliers were removed, otherwise pass 1)
    open_pdf(os.path.join(os.path.dirname(final), 'PyCALI_results.pdf'))
    keep = os.path.join(results, stem + '_final.txt_cali')
    shutil.copy(final + '_cali', keep)
    print(f'\nUsing {final}_cali')
    print(f'Copied to {keep}  <- create_cont_dynmod.py reads this file')
    print('next:  python create_cont_dynmod.py')


if __name__ == '__main__':
    main()
