#!/usr/bin/env python3.12
"""
plot_cont_hb_fluxes.py -- look at the BRAINS continuum and the integrated H-beta light curve together,
and compare their mean fractional variability (MFV).

Originally by Aidan Ferguson (2024).
Rewritten Dec 2026 (ADG): one viewer window (like sub_nar.py's) instead of one tall pop-up per error
method; setup window; the continuum is read straight from brains/<season>/ (no copy). Same four panels
and the same MFV formula as before. Aidan's version is in old_code/plot_cont_hb_fluxes.py.

The four panels, for one error method (m0, m1, ...):
  1. continuum                2. H-beta (with errors)
  3. both on one time axis, each with its own flux axis
  4. both divided by their mean

MFV = sqrt(variance - mean(err^2)) / mean        (variance with N-1)

The window: click an error method on the left to see its plots. Every plot is also saved as a PDF.

Usage (from software/):
  python plot_cont_hb_fluxes.py            <- opens the setup window (settings remembered per object)
  python plot_cont_hb_fluxes.py ../TON1187/brains/ ../TON1187/integrated/ season2 -em m0 m1 m4

Reads:
  brains/<season>/cont_dynmod_from_all_season_<season>_time_delay_checked.txt  (or another continuum, --cont)
  integrated/<season>/integrated_<season>_hb.txt_m#
Writes, in integrated/<season>/:
  lightcurve_plot_all_season_<season>_<cont>_err_m#.pdf      one per error method
  cmdoutput_plot_cont_hb_<season>_<cont>                     MFV of H-beta and continuum, and their ratio
All times are JD - 2457000.
"""

import os
import sys
import argparse
import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import setup_window as sw

sw.style_plots()

# continuum files made by create_cont_dynmod.py:  name in the window/CLI -> (file name, short tag for outputs)
CONTINUA = {
    'checked': ('cont_dynmod_from_all_season_{s}_time_delay_checked.txt', 'time_delay_checked'),
    'unchecked': ('cont_dynmod_from_all_season_{s}_unchecked_time_delay.txt', 'unchecked_time_delay'),
    'surveys': ('cont_dynmod_with_surveys_{s}.txt', 'with_surveys'),
}
PDF_SIZE = (12, 14)   # inches; the PDFs keep a fixed size, the window's plot follows the window


def mfv(flux, err):
    """Mean fractional variability: sqrt(variance - mean(err^2)) / mean  (variance with N-1, as before)."""
    excess = np.var(flux, ddof=1) - np.mean(err ** 2)
    return np.sqrt(excess) / np.mean(flux) if excess > 0 else np.nan


def draw(fig, cont, hb, em, cont_name):
    """Aidan's four panels for one error method, drawn into `fig`."""
    (t, f, e), (th, fh, eh) = cont, hb
    fig.clear()
    ax1, ax2, ax3, ax4 = fig.subplots(4, 1, sharex=True)
    xlim = (t[0] - 5, th[-1] + 5)
    pad = lambda y: (y.min() - np.std(y), y.max() + np.std(y))

    ax1.plot(t, f, 'k.', label='continuum 5100')
    ax1.set_ylim(pad(f))
    ax1.set_ylabel('Continuum')
    ax1.legend(loc=2)

    ax2.errorbar(th, fh, yerr=eh, color='r', ls='none', capsize=2.0, marker='.', ms=4, label='H-beta')
    ax2.set_ylim(pad(fh))
    ax2.set_ylabel('H-beta')
    ax2.legend(loc=2)

    l1 = ax3.plot(t, f, 'k.', label='continuum 5100')
    ax3.set_ylim(pad(f))
    ax3.set_ylabel('Continuum')
    twin = ax3.twinx()
    l2 = twin.plot(th, fh, 'r.', label='H-beta')
    twin.set_ylim(pad(fh))
    twin.set_ylabel('H-beta')
    ax3.grid()
    ax3.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc='best', framealpha=0.5)

    ax4.plot(t, f / np.mean(f), 'k.--', alpha=0.6, label='continuum')
    ax4.plot(th, fh / np.mean(fh), 'r.--', alpha=0.6, label='H-beta')
    ax4.set_ylabel('Flux / mean')
    ax4.set_xlabel('JD - 2457000')
    ax4.legend(loc=2, framealpha=0.5)

    ax1.set_xlim(xlim)
    fig.suptitle(f'{em}  |  continuum: {cont_name}')
    fig.tight_layout()


class Viewer:
    def __init__(self, results, cont, season, cont_name):
        self.results, self.cont, self.cont_name = results, cont, cont_name
        self.root = tk.Tk()
        sw.style_window(self.root, fraction=sw.REVIEW_FRACTION)
        self.root.title(f'plot_cont_hb_fluxes.py -- {season}: continuum vs H-beta')

        left = ttk.Frame(self.root, padding=6)
        left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(left, text='Error method  (click to view)').pack(anchor='w')
        self.tree = ttk.Treeview(left, columns=('hb', 'cont', 'ratio'), show='tree headings',
                                 height=len(results) + 1, selectmode='browse')
        self.tree.heading('#0', text='')
        self.tree.column('#0', width=60)
        for col, text in (('hb', 'MFV H-beta'), ('cont', 'MFV cont'), ('ratio', 'cont / H-beta')):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=130, anchor='center')
        for em, r in results.items():
            self.tree.insert('', 'end', iid=em, text=em,
                             values=(f'{r["mfv_hb"]:.4f}', f'{r["mfv_cont"]:.4f}', f'{r["ratio"]:.3f}'))
        self.tree.pack(anchor='w')
        self.tree.bind('<<TreeviewSelect>>', lambda e: self.show(self.tree.selection()[0]))
        ttk.Label(left, text='PDFs saved in:', padding=(0, 12, 0, 0)).pack(anchor='w')
        ttk.Label(left, text=os.path.dirname(next(iter(results.values()))['pdf']),
                  wraplength=380, foreground='grey').pack(anchor='w')
        ttk.Button(left, text='Close', command=self.root.destroy).pack(side=tk.BOTTOM, anchor='w', ipady=5)

        right = ttk.Frame(self.root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(9, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        first = next(iter(results))
        self.tree.selection_set(first)
        self.show(first)

    def show(self, em):
        draw(self.fig, self.cont, self.results[em]['hb'], em, self.cont_name)
        self.canvas.draw_idle()


FIELDS = [
    sw.BRAINS_DIR, sw.INTEGRATED_DIR, sw.SEASON,
    sw.Field('ems', 'Error methods', 'text', 'm0 m1 m4', 'm0 m1 m4, plus m2 m3 if sub_nar.py made them (see Notes)'),
    sw.Field('plot_cont', 'Continuum file', 'choice', 'checked',
             'checked = the time-delay-checked file given to BRAINS', options=tuple(CONTINUA)),
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        values = sw.ask_settings('plot_cont_hb_fluxes.py', FIELDS,
                                 'Plot the BRAINS continuum and integrated H-beta together and compare their MFV.',
                                 notes=sw.ERROR_METHODS_NOTE)
        values['ems'] = values['ems'].split()
        return argparse.Namespace(**values)
    parser = argparse.ArgumentParser(description='Plot continuum vs integrated H-beta. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('brains_dir', help='folder that holds the brains season folders (probably "brains")')
    parser.add_argument('integrated_dir', help='folder that holds the integrated season folders (probably "integrated")')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('-em', '--ems', nargs='+', required=True, help='error methods to plot, e.g. m0 m1 m4')
    parser.add_argument('--cont', dest='plot_cont', choices=tuple(CONTINUA), default='checked',
                        help='which create_cont_dynmod.py continuum to plot (default: checked)')
    return parser.parse_args()


def main():
    arg = get_settings()
    cont_file, tag = CONTINUA[arg.plot_cont]
    cont_file = os.path.join(arg.brains_dir, arg.season, cont_file.format(s=arg.season))
    outdir = os.path.join(arg.integrated_dir, arg.season)
    if not os.path.isfile(cont_file):
        sys.exit(f'No continuum file {cont_file}\nRun create_cont_dynmod.py first.')
    cont = np.loadtxt(cont_file, usecols=(0, 1, 2), unpack=True)

    results = {}
    log_lines = []
    for em in arg.ems:
        hb_file = os.path.join(outdir, f'integrated_{arg.season}_hb.txt_{em}')
        if not os.path.isfile(hb_file):
            print(f'{em}: no {hb_file} -- skipped (run brains_and_int_hb.py with -em {em})')
            continue
        hb = np.loadtxt(hb_file, delimiter=',', usecols=(0, 1, 2), unpack=True)
        r = dict(hb=hb, mfv_hb=mfv(hb[1], hb[2]), mfv_cont=mfv(cont[1], cont[2]),
                 pdf=os.path.join(outdir, f'lightcurve_plot_all_season_{arg.season}_{tag}_err_{em}.pdf'))
        r['ratio'] = r['mfv_cont'] / r['mfv_hb']
        fig = Figure(figsize=PDF_SIZE)
        draw(fig, cont, hb, em, os.path.basename(cont_file))
        fig.savefig(r['pdf'])
        results[em] = r
        print(f'{em}: MFV H-beta {r["mfv_hb"]:.4f}   MFV cont {r["mfv_cont"]:.4f}   '
              f'cont/H-beta {r["ratio"]:.3f}   -> {r["pdf"]}')
        log_lines += [em, f'This is MFV of hb: {r["mfv_hb"]}', f'This is MFV of cont: {r["mfv_cont"]}',
                      f'This is ratio of cont_mfv to hb_mfv: {r["ratio"]}', '']
    if not results:
        sys.exit('Nothing to plot.')
    with open(os.path.join(outdir, f'cmdoutput_plot_cont_hb_{arg.season}_{tag}'), 'w') as fh:
        fh.write('\n'.join(log_lines))

    Viewer(results, cont, arg.season, os.path.basename(cont_file)).root.mainloop()


if __name__ == '__main__':
    main()
