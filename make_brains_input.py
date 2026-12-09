#!/usr/bin/env python3.12
"""
make_brains_input.py -- gather everything one BRAINS run needs into one folder, ready to upload.

Written Dec 2026 (ADG). Does what step 9 of Aidan Ferguson's old README did by hand.

Makes <object>/brains_input/<season>/model<N>/ for each BLR model N you list (one model or several),
each one a complete BRAINS run folder containing:
  data/<continuum file>          from create_cont_dynmod.py (default: the time-delay-checked one)
  data/brains_hb_<season>.txt_m#  from brains_and_int_hb.py, for the ONE error method you choose
  param/OPTIONS2D, param/OPTIONSCON        copied from brains_resources/param/
  param_line2d                   copied from brains_resources/, with these lines filled in:
                                   FlagBLRModel  <- N
                                   FileDir       <- ./  (BRAINS writes data/ results into the run folder)
                                   Redshift      <- z from the object's `parameters` file
                                   ContinuumFile <- data/<continuum file>
                                   Line2DFile    <- data/brains_hb_<season>.txt_m#
  brains_start, post_process_start         copied from brains_resources/ (the cluster job scripts);
                                 job names set to brains[-post]-<season>-model<N>. They run in the
                                 folder you submit from: cd into the model folder, then sbatch brains_start
  parameters                     the object's parameters file

Still yours to set before running BRAINS: anything in param/OPTIONS2D and OPTIONSCON, other
param_line2d settings (e.g. BLRParFix), and the node/core numbers in brains_start and
post_process_start on the cluster.

Usage (from software/):
  python make_brains_input.py              <- opens the setup window (settings remembered per object)
  python make_brains_input.py ../TON1187/ ../TON1187/brains/ ../TON1187/brains_input/ season2 -em m0 --models 4 5 6 7 8 9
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
BLR_MODELS = range(1, 10)      # BRAINS FlagBLRModel 1-9 (6 = Pancoast et al. 2014, the one used so far)


def parse_models(text):
    """'4 5 6' or '4,5,6' or '4-9' -> [4, 5, 6]; None if anything is not a model 1-9."""
    models = []
    for part in str(text).replace(',', ' ').split():
        lo, _, hi = part.partition('-')
        try:
            models += list(range(int(lo), int(hi or lo) + 1))
        except ValueError:
            return None
    if not models or any(m not in BLR_MODELS for m in models):
        return None
    return sorted(set(models))


def models_problem(text):
    return None if parse_models(text) else 'type BLR model numbers from 1 to 9, e.g. "6" or "4 5 6 7 8 9" or "4-9"'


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

    models = parse_models(arg.brains_models)
    if not models:
        sys.exit(models_problem(arg.brains_models))
    outs = {m: os.path.join(arg.brains_input_dir, s, f'model{m}') for m in models}
    existing = [o for o in outs.values() if os.path.exists(o)]
    if existing and not arg.overwrite:
        sys.exit('Already there (they may hold your edits or BRAINS results):\n  ' + '\n  '.join(existing) +
                 '\nTick "Replace an existing folder" (or use --overwrite) to rebuild them, '
                 'or leave those models out of the list.')
    z = bt.read_parameters(params)['z']
    with open(os.path.join(arg.brains_resources, 'param_line2d')) as fh:
        template = fh.read()
    for m, out in outs.items():
        make_model_folder(arg, out, m, z, template, cont, line, params)
    print(f'\nparam_line2d: Redshift {z:g}, ContinuumFile data/{os.path.basename(cont)}, '
          f'Line2DFile data/{os.path.basename(line)}')
    print('Before running BRAINS: check param/OPTIONS2D and OPTIONSCON, and set the nodes/cores in '
          'brains_start and post_process_start on the cluster.\n'
          'Upload each model folder and run BRAINS inside it.')


def make_model_folder(arg, out, model, z, template, cont, line, params):
    """One complete BRAINS run folder for BLR model `model`."""
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'data'))

    shutil.copy(cont, os.path.join(out, 'data'))
    shutil.copy(line, os.path.join(out, 'data'))
    shutil.copytree(os.path.join(arg.brains_resources, 'param'), os.path.join(out, 'param'))
    for name in TEMPLATES[1:]:
        shutil.copy(os.path.join(arg.brains_resources, name), out)
    for name, prefix in (('brains_start', 'brains'), ('post_process_start', 'brains-post')):
        job = os.path.join(out, name)                # name the cluster jobs after the season and model
        with open(job) as fh:
            script = fh.read()
        script = re.sub(r'^(#SBATCH --job-name=)\S*', rf'\g<1>{prefix}-{arg.season}-model{model}', script,
                        count=1, flags=re.M)
        with open(job, 'w') as fh:
            fh.write(script)
    shutil.copy(params, out)

    text = set_value(template, 'FlagBLRModel', str(model))
    text = set_value(text, 'FileDir', './')            # BRAINS writes its results into FileDir: the run folder itself
    text = set_value(text, 'Redshift', f'{z:g}')
    text = set_value(text, 'ContinuumFile', 'data/' + os.path.basename(cont))
    text = set_value(text, 'Line2DFile', 'data/' + os.path.basename(line))
    with open(os.path.join(out, 'param_line2d'), 'w') as fh:
        fh.write(text)

    print(f'BLR model {model} ({arg.brains_em}): {out}')
    for root, dirs, files in sorted(os.walk(out)):
        for f in sorted(files):
            print('  ' + os.path.relpath(os.path.join(root, f), out))


def default_resources(v, object_dir):
    return os.path.relpath(DEFAULT_RESOURCES, object_dir)


FIELDS = [
    sw.SPECTRA_DIR, sw.BRAINS_DIR,
    sw.Field('brains_input_dir', 'BRAINS input folder', 'outdir', 'brains_input',
             'run folders go in <this>/<season>/model<N>/'),
    sw.SEASON,
    sw.Field('brains_models', 'BLR models to run', 'text', '6',
             'only the models you will run: e.g. 6, or 4 5 6 7 8 9, or 4-9', check=models_problem),
    sw.Field('brains_em', 'H-beta error method', 'choice', 'm0', 'one line file per BRAINS run (see Notes)',
             options=('m0', 'm1', 'm2', 'm3', 'm4')),
    sw.Field('brains_cont', 'Continuum file', 'choice', 'checked',
             'checked = time-delay-checked file from create_cont_dynmod.py', options=tuple(CONTINUA)),
    sw.Field('brains_resources', 'brains_resources folder', 'dir', default_resources,
             'templates: param/, param_line2d, brains_start, post_process_start'),
    sw.Field('overwrite', 'Replace an existing folder', 'bool', 'no',
             'deletes and rebuilds those model<N>/ folders (your edits there are lost)', remember=False),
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
    parser.add_argument('brains_input_dir', help='output; run folders go in <this>/<season>/model<N>/')
    parser.add_argument('season', help='season name, e.g. season2')
    parser.add_argument('-em', dest='brains_em', default='m0', help='H-beta error method (default m0)')
    parser.add_argument('--cont', dest='brains_cont', choices=tuple(CONTINUA), default='checked',
                        help='which create_cont_dynmod.py continuum (default: checked)')
    parser.add_argument('--resources', dest='brains_resources', default=DEFAULT_RESOURCES,
                        help=f'brains_resources folder (default {DEFAULT_RESOURCES})')
    parser.add_argument('--models', dest='brains_models', nargs='+', default=['6'],
                        help='BLR models to make run folders for, e.g. --models 4 5 6 7 8 9 (default 6)')
    parser.add_argument('--overwrite', action='store_true', help='rebuild model folders that already exist')
    a = parser.parse_args()
    a.brains_models = ' '.join(a.brains_models)
    return a


def main():
    make_input(get_settings())


if __name__ == '__main__':
    main()
