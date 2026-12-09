"""
brains_and_int_hb.py -- build the BRAINS H-beta line file and the integrated H-beta light curve.

Originally by Thea Zastrocky, modified by Aidan Ferguson (2024).
Rewritten Oct 2026 (ADG): helper functions, no copying into test/, nb checked on every night,
and the integrated-flux error now uses rest-frame pixel spacing (it used observed-frame before).

For each night and each error method (m0, m1, ...):
  1. read jd + systematic error from the header of <night>_combined.txt   (spectra folder;
     night list from combined.txt_season#, or flux.lst_season# if that file does not exist)
  2. read the narrow-line-subtracted spectrum <night>_combined.txt.nar_sub_m#  (nar_sub/season#/, REST frame)
  3. subtract a straight-line continuum under H-beta (median of the left and right windows in `parameters`)
  4. BRAINS line file   : the H-beta profile, wavelengths shifted back to OBSERVED frame
     integrated file    : the profile summed over REST-frame wavelength

Usage (from software/):
  python brains_and_int_hb.py              <- opens the setup window (settings remembered per object)
  python brains_and_int_hb.py ../TON1187/ ../TON1187/nar_sub/ ../TON1187/brains/ ../TON1187/integrated/ season2 -em m0 m1 m4

Writes:
  brains/season#/brains_hb_season#.txt_m#                 '# ne nb', then per night '# time' + nb rows of  wave flux err
  integrated/season#/integrated_season#_hb.txt_m#         time,flux,err   (one row per night)
  integrated/season#/cmdoutput_brains_and_int_season#.txt_m#   log of negative-flux offsets
All times are JD - 2457000.
"""

import os
import sys
import argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import brains_tools as bt
import setup_window as sw


def get_syserr(path):
    """Systematic error of one night: standard error of the per-exposure offsets in the header."""
    jd, values = bt.read_epoch_header(path)
    if len(values) < 2:
        return 0.0
    return np.std(values, ddof=1) / len(values)**0.5


def readspec(combined_path, narsub_path):
    """Read one night: jd and syserr from the combined file header, spectrum from the nar_sub file."""
    jd, values = bt.read_epoch_header(combined_path)
    syserr = get_syserr(combined_path)
    wave, flux, err = np.loadtxt(narsub_path, delimiter=',', unpack=True)
    return jd, wave, flux, err, syserr


def hb_flux_func(wave, flux, err, syserr, p, label, log):
    """Isolate the broad H-beta profile of one night and integrate it.

    wave must be REST frame. p is the dict from bt.read_parameters.
    Returns (wave_hb, fhb, efhb) for the BRAINS file (wave_hb in OBSERVED frame)
    and (wave_hb_int, fhb_int, efhb_int) for the integrated light curve (REST frame).
    """
    # median flux and mean wavelength of the two continuum windows
    left = (wave >= p['con_l_1']) & (wave < p['con_l_2'])
    right = (wave >= p['con_r_1']) & (wave < p['con_r_2'])
    wavecl, mediancl = np.mean(wave[left]), np.median(flux[left])
    wavecr, mediancr = np.mean(wave[right]), np.median(flux[right])

    # straight line between the two windows, subtracted under H-beta
    hb = (wave >= p['hb_1']) & (wave < p['hb_2'])
    wave_hb, efagn = wave[hb], err[hb]
    fhb = flux[hb] - np.interp(wave_hb, [wavecl, wavecr], [mediancl, mediancr])

    wave_hb_int = wave_hb.copy()               # rest frame, for integration
    dlam = wave_hb_int[1] - wave_hb_int[0]
    fhb_int = np.sum(fhb) * dlam

    # if any bin went negative, raise the whole profile so its minimum is zero
    if np.any(fhb < 0):
        bt.say(f'H-beta flux is negative after linear continuum fit subtraction for file: {label}', log)
        bt.say(f'Integrated flux before using offset: {fhb_int}', log)
        bt.say(f'Min of H-beta flux array is: {min(fhb)}', log)
        fhb += -min(fhb)
        fhb_int = np.sum(fhb) * dlam
        bt.say(f'Integrated flux after using offset: {fhb_int}', log)
        bt.say(f'Min of H-beta flux array is now: {min(fhb)}\n', log)

    efhb_int = np.sum(efagn**2)**0.5 * dlam
    efhb_int = (efhb_int**2 + (syserr * fhb_int)**2)**0.5

    wave_hb = wave_hb * (1 + p['z'])           # observed frame, which BRAINS wants
    return wave_hb, fhb, efagn, wave_hb_int, fhb_int, efhb_int


def count_hb_bins(path, hb_1, hb_2):
    """Number of wavelength bins with hb_1 <= wave < hb_2 in one nar_sub file."""
    wave = np.loadtxt(path, delimiter=',', usecols=0)
    return np.sum((wave >= hb_1) & (wave < hb_2))


def run_error_method(em, arg, p):
    """Write the BRAINS line file and the integrated file for one error method (m0, m1, ...)."""
    season = arg.season
    nardir = os.path.join(arg.nar_sub_dir, season)
    names1 = bt.night_list(arg.spectra_dir, season)
    names2 = np.loadtxt(os.path.join(nardir, 'nar_sub_combined.txt_' + season + '_' + em), dtype=str, ndmin=1)
    if len(names1) != len(names2):
        sys.exit(f'{em}: {len(names1)} nights in combined.txt_{season} but {len(names2)} nar_sub files.')

    # BRAINS needs the same number of bins (nb) in every night's block
    counts = [count_hb_bins(os.path.join(nardir, n), p['hb_1'], p['hb_2']) for n in names2]
    if len(set(counts)) > 1:
        sys.exit(f'Nights have different numbers of H-beta bins: {sorted(set(counts))}. '
                 'BRAINS needs the same nb for every night.')
    ne, nb = len(names1), counts[0]

    brains_season = os.path.join(arg.brains_dir, season)
    int_season = os.path.join(arg.integrated_dir, season)
    os.makedirs(brains_season, exist_ok=True)
    os.makedirs(int_season, exist_ok=True)
    brains_file = os.path.join(brains_season, f'brains_hb_{season}.txt_{em}')
    int_file = os.path.join(int_season, f'integrated_{season}_hb.txt_{em}')
    log_file = os.path.join(int_season, f'cmdoutput_brains_and_int_{season}.txt_{em}')

    with open(brains_file, 'w') as out, open(int_file, 'w') as out2, open(log_file, 'w') as log:
        out.write(f'# {ne} {nb}\n')
        for name1, name2 in zip(names1, names2):
            combined = os.path.join(arg.spectra_dir, name1)
            jd, wave, flux, err, syserr = readspec(combined, os.path.join(nardir, name2))
            jd = jd - 2457000
            wave_hb, hb_flux, hb_err, wave_hb_int, fhb_int, efhb_int = hb_flux_func(
                wave, flux, err, syserr, p, f'{combined}, {em}', log)

            out.write(f'# {jd}\n')
            np.savetxt(out, np.column_stack([wave_hb, hb_flux, hb_err]), fmt='%.10g')
            out.write('\n')
            out2.write(f'{jd},{fhb_int},{efhb_int}\n')

    print(f'{em}: wrote {brains_file}  ({ne} nights x {nb} bins)')
    print(f'{em}: wrote {int_file}')


# boxes in the setup window (used when the script is run with no arguments)
FIELDS = [
    sw.SPECTRA_DIR, sw.NAR_SUB_DIR, sw.BRAINS_DIR, sw.INTEGRATED_DIR, sw.SEASON,
    sw.Field('ems', 'Error methods', 'text', 'm0 m1 m4', 'm0 m1 m4, plus m2 m3 if sub_nar.py made them (see Notes)'),
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        values = sw.ask_settings('brains_and_int_hb.py', FIELDS,
                                 'Build the BRAINS H-beta line file and the integrated H-beta light curve.',
                                 notes=sw.ERROR_METHODS_NOTE)
        values['ems'] = values['ems'].split()
        return argparse.Namespace(**values)
    parser = argparse.ArgumentParser(description='Build the BRAINS H-beta line file and integrated H-beta fluxes. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('spectra_dir', help='folder with the *_combined.txt spectra, parameters, and flux.lst_season#')
    parser.add_argument('nar_sub_dir', help='folder that holds the nar_sub season folders (probably "nar_sub")')
    parser.add_argument('brains_dir', help='folder that holds the brains season folders (probably "brains")')
    parser.add_argument('integrated_dir', help='folder that holds the integrated season folders (probably "integrated")')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('-em', '--ems', nargs='+', required=True, help='error methods to use, e.g. m0 m1 m4')
    return parser.parse_args()


def main():
    arg = get_settings()
    p = bt.read_parameters(os.path.join(arg.spectra_dir, 'parameters'))
    for em in arg.ems:
        run_error_method(em, arg, p)


if __name__ == '__main__':
    main()
