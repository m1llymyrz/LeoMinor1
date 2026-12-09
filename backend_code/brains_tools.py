"""
brains_tools.py -- small helpers shared by every BRAINS prep script.

Import with:   import brains_tools as bt

Nothing here does science. It only reads/writes files and asks questions,
so the stage scripts can stay short.
"""

import os
import numpy as np


# ---------------------------------------------------------------- files

def read_parameters(path):
    """Read a 'key value  # comment' file (like `parameters`) into a dict.

    Numbers come back as floats, everything else as strings.
    Lines that are blank, comments, or '-----' separators are skipped.
    If a key appears twice, the last one wins.
    """
    params = {}
    with open(path) as fh:
        for line in fh:
            line = line.split('#')[0].strip()
            if not line or line.startswith('-'):
                continue
            key, value = line.split()[:2]
            try:
                params[key] = float(value)
            except ValueError:
                params[key] = value
    return params


def read_settings(path):
    """Read a settings file ('key value' per line, value may contain spaces) into a dict of strings.

    Returns an empty dict if the file does not exist.
    """
    settings = {}
    if not os.path.isfile(path):
        return settings
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(None, 1)
            settings[parts[0]] = parts[1] if len(parts) > 1 else ''
    return settings


def write_settings(path, new_values):
    """Update a settings file with new_values (dict), keeping every other key already in it."""
    settings = read_settings(path)
    settings.update({k: str(v) for k, v in new_values.items()})
    with open(path, 'w') as fh:
        fh.write('# BRAINS prep settings for this object -- written by the setup windows.\n'
                 '# Folders are relative to this file. Safe to edit by hand: key  value\n')
        for key in sorted(settings):
            fh.write(f'{key:24s} {settings[key]}\n')


def read_columns(path, delimiter=None):
    """Read a plain table of numbers. Lines starting with '#' are skipped.

    Returns one array per column, e.g.  wave, flux, err = read_columns(f)
    delimiter=None means any whitespace; use ',' for comma files.
    """
    return np.loadtxt(path, comments='#', delimiter=delimiter, unpack=True)


def write_columns(path, *columns, delimiter=' ', header=None):
    """Write equal-length arrays side by side, one row per line.

    header (optional) is written first, as-is, with no '#' added.
    """
    with open(path, 'w') as fh:
        if header:
            fh.write(header.rstrip('\n') + '\n')
        np.savetxt(fh, np.column_stack(columns), delimiter=delimiter, fmt='%.10g')


def night_list(spectra_dir, season):
    """Names of the *_combined.txt nights of a season, in order.

    From combined.txt_<season> if it exists, otherwise from the first column of flux.lst_<season>.
    """
    path = os.path.join(spectra_dir, 'combined.txt_' + season)
    if os.path.isfile(path):
        return np.loadtxt(path, dtype=str, ndmin=1)
    return np.loadtxt(os.path.join(spectra_dir, 'flux.lst_' + season), dtype=str, skiprows=1, usecols=0, ndmin=1)


def read_epoch_header(path):
    """Return (jd, syserr_list) from the first line of a *_combined.txt file.

    That line looks like:   #  jd: 2459590.838725  syserr: [-0.0157 ...]
    """
    with open(path) as fh:
        first = fh.readline()
    jd = float(first.split('jd:')[1].split()[0])
    syserr = [float(x) for x in first.split('[')[1].split(']')[0].split()]
    return jd, syserr


def say(message, logfile=None):
    """Print a message, and also write it to an open log file if one is given."""
    print(message)
    if logfile is not None:
        logfile.write(message + '\n')


def to_reduced_jd(t):
    """Return times as JD - 2457000. Times already in that system pass through."""
    t = np.asarray(t, dtype=float)
    return np.where(t > 2400000, t - 2457000, t)


# ---------------------------------------------------------------- science-lite

def correct_extinction(wave_obs, flux, err, lambda_file):
    """Multiply flux and err by the MW extinction factor 10**(0.4*A_lambda).

    lambda_file has 2 columns: observed wavelength (A), factor.
    wave_obs must be OBSERVED frame. Wavelength is returned unchanged.
    """
    table_wave, table_factor = read_columns(lambda_file)
    factor = np.interp(wave_obs, table_wave, table_factor)
    return flux * factor, err * factor


def in_window(x, low, high):
    """True where low <= x <= high."""
    return (x >= low) & (x <= high)


# ---------------------------------------------------------------- questions

YES = {'y', 'yes'}
NO = {'n', 'no'}


def ask_yes_no(question, default=None):
    """Ask a y/n question until the answer is understood.

    Accepts y/yes/n/no in any case. Pressing Enter gives `default`
    (if one is set). Anything else just asks again -- a typo never
    counts as 'no'.
    """
    hint = {True: ' [Y/n] ', False: ' [y/N] ', None: ' [y/n] '}[default]
    while True:
        answer = input(question + hint).strip().lower()
        if answer in YES:
            return True
        if answer in NO:
            return False
        if answer == '' and default is not None:
            return default
        print('  Please type y or n.')


def ask_number(question, default=None, low=None, high=None):
    """Ask for a number until a valid one is given.

    Enter gives `default` (if set). low/high (optional) are inclusive limits.
    """
    hint = f' [{default}] ' if default is not None else ' '
    while True:
        answer = input(question + hint).strip()
        if answer == '' and default is not None:
            return default
        try:
            value = float(answer)
        except ValueError:
            print('  That is not a number, try again.')
            continue
        if (low is not None and value < low) or (high is not None and value > high):
            print(f'  Must be between {low} and {high}.')
            continue
        return value
