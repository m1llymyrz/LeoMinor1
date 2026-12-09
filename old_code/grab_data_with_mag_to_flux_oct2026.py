#!/usr/bin/env python3.12
"""
grab_data.py -- build the PyCALI input file: WIRO 5100 A continuum + chosen ZTF light curves.

Originally by Thea Zastrocky, modified by Aidan Ferguson (2024) and ADG (Aug 2026).
Rewritten Oct 2026 (ADG): ZTF + WIRO only (no ASAS-SN), bands chosen at run time,
ZTF sources chosen on the sky with ztf_sky_picker.py, time window set from the H-beta lag,
direct IRSA download (ztfquery kept timing out).

Steps:
  1. read the WIRO nights (time, f5100, ef5100) from flux.lst_season#
  2. choose ZTF bands (g, r, i) -- asked if --bands is not given
  3. download every ZTF detection within --radius arcsec (saved, so later runs reuse it)
  4. keep the chosen bands, short exposures, and the time window around the season
  5. sky picker: choose which ZTF sources (oids) are the galaxy center
  6. convert ZTF magnitudes to flux
  7. write the PyCALI file: one '# CODE N' block for WIRO, then one per kept ZTF oid

Usage (from software/):
  python grab_data.py                      <- opens the setup window (settings remembered per object)
  python grab_data.py ../TON1187/ ../TON1187/pycali/ season2 --ra 153.26326 --dec 35.85662 --lag 40 --bands r

Writes, in <pycali folder>/<season>/:
  ztf_raw.csv                  everything IRSA returned (delete it, or use --refresh, to download again)
  ztf_keep.txt                 the ZTF oids you kept in the sky picker (next run starts from these)
  <season>_cont_combined.txt   PyCALI input  ->  next: python run_pycali.py <this file>
All times are JD - 2457000.
"""

import os
import sys
import argparse
import urllib.request
import numpy as np
import pandas as pd
import brains_tools as bt
import setup_window as sw
from ztf_sky_picker import pick_sources

BANDS = {'g': 'zg', 'r': 'zr', 'i': 'zi'}
# approximate ZTF band edges in Angstrom (g, r from the old grab_data.py; i from the ZTF filter curves)
BAND_EDGES = {'g': (3970, 5613), 'r': (5500, 7394), 'i': (6800, 9000)}
IRSA_URL = 'https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE%20{ra}%20{dec}%20{r}&FORMAT=csv'


# ---------------------------------------------------------------- YOUR FUNCTIONS (fill these in)

def time_window(nights, lag, factor, pad):
    """Start and end time (JD-2457000) of the ZTF data to keep.

    nights : array of H-beta night times (JD-2457000)
    start  : `factor * lag` days before the FIRST night
    end    : `pad` days after the LAST night
    Return (start, end).
    """
    nights = np.asarray(nights, dtype=float)
    start = nights.min() - factor * lag
    end = nights.max() + pad
    return start, end


def mag_to_flux(mag, magerr):
    """Convert ZTF magnitudes to flux and flux error (arrays in, two arrays out).

    Only relative fluxes matter: PyCALI fits a scale and shift for every data set.
    ZTF gives magnitudes, PyCALI needs flux!! So we'll convert using the standard formula:
    
    flux_0 = 10**(-0.4 * mag)
    
    for flux error, we use 2.5/10. This is a fixed value that converts log base 10 times 2.5 into ln. 
    """
    ferr_const = 2.5 / np.log(10)
    fnu = 3631e-23 * 10**(-0.4 * mag)
    flam = fnu * 2.998e18 / 5100**2
    flam_err = flam * magerr / ferr_const
    return flam, flam_err


def write_pycali_file(path, blocks):
    """Write the PyCALI input file.

    blocks : dict  {code: (time, flux, err)}, e.g. {'WIRO': (t, f, e), 'ZTF_r_667_...': (...)}
    For each code write one line   '# CODE N'   (N = number of points),
    then N lines of   time flux err.
    """
    with open(path, 'w') as fh:
        for code, (t, f, e) in blocks.items():
            fh.write(f'# {code} {len(t)}\n')
            np.savetxt(fh, np.column_stack([t, f, e]), fmt='%.6f %.6e %.6e')


# ---------------------------------------------------------------- plumbing

def read_wiro(flux_lst):
    """WIRO nights from flux.lst_season#: time (JD-2457000), f5100, ef5100."""
    t, f, e = np.loadtxt(flux_lst, skiprows=1, usecols=(1, 2, 3), unpack=True)
    return bt.to_reduced_jd(t), f, e


def choose_bands(given):
    """Bands from --bands, or ask. Returns a list like ['g', 'r']."""
    bands = given
    while not bands:
        answer = input('Which ZTF bands? (any of g r i, separated by spaces, e.g. "r" or "g r"): ')
        bands = answer.lower().replace(',', ' ').split()
        bad = [b for b in bands if b not in BANDS]
        if bad or not bands:
            print(f'  Not understood: {" ".join(bad) or "(nothing)"}. Use g, r and/or i.')
            bands = []
    return sorted(set(bands), key='gri'.index)


def warn_hbeta_contamination(bands, p):
    """Warn for every chosen band that contains observed-frame H-beta."""
    hb_obs = (p['hb_1'] + p['hb_2']) / 2 * (1 + p['z'])
    for b in bands:
        lo, hi = BAND_EDGES[b]
        if lo <= hb_obs <= hi:
            print(f'WARNING: observed H-beta (~{hb_obs:.0f} A) falls inside ZTF {b} ({lo}-{hi} A), '
                  f'so the {b}-band "continuum" includes some H-beta flux.')


def download_ztf(ra, dec, radius_arcsec, csv_path, refresh=False):
    """All ZTF detections within radius_arcsec, as a table. Saved to csv_path and reused next time."""
    if os.path.isfile(csv_path) and not refresh:
        print(f'Using saved ZTF download {csv_path}  (use --refresh to download again)')
        return pd.read_csv(csv_path)
    url = IRSA_URL.format(ra=ra, dec=dec, r=radius_arcsec / 3600)
    print(f'Downloading ZTF light curves from IRSA (often 30-60 s)...\n  {url}')
    try:
        with urllib.request.urlopen(url, timeout=300) as response:
            text = response.read().decode()
    except Exception as err:
        sys.exit(f'IRSA download failed: {err}\nTry again later; IRSA is sometimes slow or down.')
    if not text.startswith('oid,'):
        sys.exit('IRSA did not send ZTF data. It sent:\n' + text[:300])
    with open(csv_path, 'w') as fh:
        fh.write(text)
    return pd.read_csv(csv_path)


def select_ztf(df, bands, start, end, max_exptime=100):
    """Rows in the chosen bands, inside the time window, with exposure time <= max_exptime (as before)."""
    t = df['hjd'] - 2457000
    keep = df['filtercode'].isin([BANDS[b] for b in bands]) & (t > start) & (t < end) & (df['exptime'] <= max_exptime)
    return df[keep]


def ztf_blocks(df):
    """{code: (time, flux, err)} with one block per ZTF oid; code = ZTF_<band>_<field> (e.g. ZTF_r_667).

    Codes must stay <= 20 characters: PyCALI's plot_results stores codes in 20-character
    strings, and longer codes lose their raw-data points in PyCALI_results.pdf.
    A second kept oid in the same band and field gets _2, a third _3, ...
    (the full oid of every kept source is listed in ztf_keep.txt).
    """
    blocks = {}
    for oid, d in df.groupby('oid'):
        base = f'ZTF_{d["filtercode"].iloc[0][1]}_{d["field"].iloc[0]}'
        code, n = base, 2
        while code in blocks:                    # same band + field already used
            code, n = f'{base}_{n}', n + 1
        flux, err = mag_to_flux(d['mag'].to_numpy(), d['magerr'].to_numpy())
        blocks[code] = (d['hjd'].to_numpy() - 2457000, flux, err)
        print(f'  {code:12s} = oid {oid}')
    return blocks


# boxes in the setup window (used when the script is run with no arguments)
FIELDS = [
    sw.SPECTRA_DIR, sw.PYCALI_DIR, sw.SEASON,
    sw.Field('ra', 'RA (degrees)', 'float', '', 'target position, e.g. from NED'),
    sw.Field('dec', 'Dec (degrees)', 'float', ''),
    sw.Field('radius', 'ZTF search radius (")', 'float', 5, 'everything inside is shown in the sky picker'),
    sw.LAG,
    sw.Field('bands', 'ZTF bands', 'bands', 'r', 'g contains H-beta for z ~ 0.05-0.15'),
    sw.Field('ztf_window_factor', 'ZTF start (number of lags)', 'float', 2.0,
             'how many LAGS (not days) before the first night ZTF data is kept: '
             '2 x 40-day lag = 80 days'),
    sw.PAD,
    sw.Field('refresh', 'Download ZTF again', 'bool', 'no', 'otherwise reuse the saved ztf_raw.csv', remember=False),
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        return argparse.Namespace(**sw.ask_settings(
            'grab_data.py', FIELDS, 'Build the PyCALI input file (WIRO + ZTF) for one season.'))
    parser = argparse.ArgumentParser(description='Build the PyCALI input file from WIRO + ZTF. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('spectra_dir', help='folder with flux.lst_season# and parameters')
    parser.add_argument('pycali_dir', help='folder that holds the pycali season folders (probably "pycali")')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('--ra', type=float, required=True, help='target RA in degrees')
    parser.add_argument('--dec', type=float, required=True, help='target Dec in degrees')
    parser.add_argument('--lag', type=float, required=True, help='approximate H-beta lag in days')
    parser.add_argument('--bands', nargs='+', choices=list(BANDS), help='ZTF bands (asked if not given)')
    parser.add_argument('--radius', type=float, default=5, help='ZTF search radius in arcsec (default 5)')
    parser.add_argument('--factor', dest='ztf_window_factor', type=float, default=2.0,
                        help='keep ZTF from factor*lag days before the first night (default 2; '
                             'create_cont_dynmod.py then trims to 1.4*lag or reaches back)')
    parser.add_argument('--pad', type=float, default=2, help='days kept after the last night (default 2)')
    parser.add_argument('--refresh', action='store_true', help='download from IRSA again even if ztf_raw.csv exists')
    return parser.parse_args()


def main():
    arg = get_settings()
    outdir = os.path.join(arg.pycali_dir, arg.season)
    os.makedirs(outdir, exist_ok=True)
    p = bt.read_parameters(os.path.join(arg.spectra_dir, 'parameters'))

    t_wiro, f_wiro, e_wiro = read_wiro(os.path.join(arg.spectra_dir, 'flux.lst_' + arg.season))
    start, end = time_window(t_wiro, arg.lag, arg.ztf_window_factor, arg.pad)
    print(f'{len(t_wiro)} WIRO nights, {t_wiro.min():.2f}-{t_wiro.max():.2f};  ZTF window {start:.2f}-{end:.2f}')

    bands = choose_bands(arg.bands)
    warn_hbeta_contamination(bands, p)

    raw = download_ztf(arg.ra, arg.dec, arg.radius, os.path.join(outdir, 'ztf_raw.csv'), arg.refresh)
    ztf = select_ztf(raw, bands, start, end)
    print(f'{len(raw)} ZTF detections downloaded, {len(ztf)} in bands {" ".join(bands)} inside the window')
    if ztf.empty:
        sys.exit('No ZTF data left. Try other bands, a larger search radius, or a larger window factor.')

    keep = pick_sources(ztf, arg.ra, arg.dec, arg.radius, os.path.join(outdir, 'ztf_keep.txt'),
                        title=f'{arg.season}: choose the galaxy-center ZTF sources')
    if not keep:
        sys.exit('No ZTF sources chosen; nothing written.')
    ztf = ztf[ztf['oid'].isin(keep)]

    blocks = {'WIRO': (t_wiro, f_wiro, e_wiro)}
    blocks.update(ztf_blocks(ztf))
    out = os.path.join(outdir, f'{arg.season}_cont_combined.txt')
    write_pycali_file(out, blocks)
    for code, (t, f, e) in blocks.items():
        print(f'  {code:32s} {len(t):5d} points')
    print(f'wrote {out}\nnext:  python run_pycali.py')


if __name__ == '__main__':
    main()
