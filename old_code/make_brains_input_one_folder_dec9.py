#!/usr/bin/env python3.12
"""
make_brains_input.py -- gather everything one BRAINS run needs into one folder, ready to upload.

Written Dec 2026 (ADG). Does what step 9 of Aidan Ferguson's old README did by hand.

Makes <object>/brains_input/<season>/ containing:
  data/<continuum file>          from create_cont_dynmod.py (default: the time-delay-checked one)
  data/brains_hb_<season>.txt_m#  from brains_and_int_hb.py, for the ONE error method you choose
  param/OPTIONS2D, param/OPTIONSCON        copied from brains_resources/param/
  param_line2d                   copied from brains_resources/, with these lines filled in:
                                   Redshift      <- z from the object's `parameters` file
                                   ContinuumFile <- data/<continuum file>
                                   Line2DFile    <- data/brains_hb_<season>.txt_m#
  brains_start, post_process_start         copied from brains_resources/ (the cluster job scripts)
  parameters                     the object's parameters file

Still yours to set before running BRAINS: FlagBLRModel (the BLR model number) in param_line2d,
anything in param/OPTIONS2D and OPTIONSCON, and the node/core numbers in brains_start and
post_process_start on the cluster.

Usage (from software/):
  python make_brains_input.py              <- opens the setup window (settings remembered per object)
  python make_brains_input.py ../TON1187/ ../TON1187/brains/ ../TON1187/brains_input/ season2 -em m0
"""

import os
import re
import sys
import shutil
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend_code'))  # helpers live in backend_code/
import brains_tools as bt
import setup_window as sw

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESOURCES = os.path.normpath(os.path.join(HERE, '..', '..', 'brains_resources'))
# continuum files made by create_cont_dynmod.py (same names as in plot_cont_hb_fluxes.py)
CONTINUA = {
    'checked': 'cont_dynmod_from_all_season_{s}_time_delay_checked.txt',
    'unchecked': 'cont_dynmod_from_all_season_{s}_unchecked_time_delay.txt',
    'surveys': 'cont_dynmod_with_surveys_{s}.txt',
}
TEMPLATES = ('param_line2d', 'brains_start', 'post_process_start')


def set_value(text, key, value):
    """Replace the value of `key` in a BRAINS parameter file, keeping the spacing and the % comment."""
    pattern = re.compile(rf'^({key}\s+)(\S+)', re.MULTILINE)
    if not pattern.search(text):
        sys.exit(f'param_line2d has no "{key}" line -- is the template right?')
    return pattern.sub(lambda m: m.group(1) + value.ljust(len(m.group(2))), text, count=1)


def make_input(arg):
    s = arg.season
    cont = os.path.join(arg.brains_dir, s, CONTINUA[arg.brains_cont].format(s=s))
    line = os.path.join(arg.brains_dir, s, f'brains_hb_{s}.txt_{arg.brains_em}')
    params = os.path.join(arg.spectra_dir, 'parameters')
    for path, made_by in ((cont, 'create_cont_dynmod.py'), (line, 'brains_and_int_hb.py'), (params, None)):
        if not os.path.isfile(path):
            sys.exit(f'Missing {path}' + (f'\nRun {made_by} first.' if made_by else ''))
    for name in TEMPLATES + ('param',):
        if not os.path.exists(os.path.join(arg.brains_resources, name)):
            sys.exit(f'brains_resources folder {arg.brains_resources} has no {name}')

    out = os.path.join(arg.brains_input_dir, s)
    if os.path.exists(out) and not arg.overwrite:
        sys.exit(f'{out} already exists (it may hold your edits or BRAINS results).\n'
                 'Tick "Replace an existing folder" (or use --overwrite) to rebuild it.')
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'data'))

    shutil.copy(cont, os.path.join(out, 'data'))
    shutil.copy(line, os.path.join(out, 'data'))
    shutil.copytree(os.path.join(arg.brains_resources, 'param'), os.path.join(out, 'param'))
    for name in TEMPLATES[1:]:
        shutil.copy(os.path.join(arg.brains_resources, name), out)
    shutil.copy(params, out)

    z = bt.read_parameters(params)['z']
    with open(os.path.join(arg.brains_resources, 'param_line2d')) as fh:
        text = fh.read()
    text = set_value(text, 'Redshift', f'{z:g}')
    text = set_value(text, 'ContinuumFile', 'data/' + os.path.basename(cont))
    text = set_value(text, 'Line2DFile', 'data/' + os.path.basename(line))
    with open(os.path.join(out, 'param_line2d'), 'w') as fh:
        fh.write(text)

    print(f'BRAINS input for {s} ({arg.brains_em}) in {out}:')
    for root, dirs, files in sorted(os.walk(out)):
        for f in sorted(files):
            print('  ' + os.path.relpath(os.path.join(root, f), out))
    print(f'param_line2d: Redshift {z:g}, ContinuumFile data/{os.path.basename(cont)}, '
          f'Line2DFile data/{os.path.basename(line)}')
    print('Before running BRAINS: set FlagBLRModel in param_line2d, check param/OPTIONS2D and OPTIONSCON,\n'
          'and set the nodes/cores in brains_start and post_process_start on the cluster.')


def default_resources(v, object_dir):
    return os.path.relpath(DEFAULT_RESOURCES, object_dir)


FIELDS = [
    sw.SPECTRA_DIR, sw.BRAINS_DIR,
    sw.Field('brains_input_dir', 'BRAINS input folder', 'outdir', 'brains_input', 'the run folder goes in <this>/<season>/'),
    sw.SEASON,
    sw.Field('brains_em', 'H-beta error method', 'choice', 'm0', 'one line file per BRAINS run (see Notes)',
             options=('m0', 'm1', 'm2', 'm3', 'm4')),
    sw.Field('brains_cont', 'Continuum file', 'choice', 'checked',
             'checked = time-delay-checked file from create_cont_dynmod.py', options=tuple(CONTINUA)),
    sw.Field('brains_resources', 'brains_resources folder', 'dir', default_resources,
             'templates: param/, param_line2d, brains_start, post_process_start'),
    sw.Field('overwrite', 'Replace an existing folder', 'bool', 'no',
             'deletes and rebuilds <season>/ (your edits there are lost)', remember=False),
]


def get_settings():
    """Settings from the command line if any were typed, otherwise from the setup window."""
    if len(sys.argv) == 1:
        return argparse.Namespace(**sw.ask_settings(
            'make_brains_input.py', FIELDS,
            'Gather the BRAINS input files and run templates into one folder, ready to upload to the cluster.',
            notes=sw.ERROR_METHODS_NOTE))
    parser = argparse.ArgumentParser(description='Gather the BRAINS input files into one folder. '
                                                 'Run with no arguments to get the setup window.')
    parser.add_argument('spectra_dir', help='folder with the parameters file')
    parser.add_argument('brains_dir', help='folder that holds the brains season folders (probably "brains")')
    parser.add_argument('brains_input_dir', help='output; the run folder goes in <this>/<season>/')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('-em', dest='brains_em', default='m0', help='H-beta error method (default m0)')
    parser.add_argument('--cont', dest='brains_cont', choices=tuple(CONTINUA), default='checked',
                        help='which create_cont_dynmod.py continuum (default: checked)')
    parser.add_argument('--resources', dest='brains_resources', default=DEFAULT_RESOURCES,
                        help=f'brains_resources folder (default {DEFAULT_RESOURCES})')
    parser.add_argument('--overwrite', action='store_true', help='rebuild <season>/ if it already exists')
    return parser.parse_args()


def main():
    make_input(get_settings())


if __name__ == '__main__':
    main()
