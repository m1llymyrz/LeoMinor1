"""
setup_window.py -- the setup window every BRAINS prep script opens when it is run with no arguments.

You choose an OBJECT FOLDER (e.g. example_brains/TON1187/). Its settings file, brains_settings.txt,
fills in every box with what you used last time; press Run and the answers are checked, saved back
to that file, and handed to the script. Mistakes (a missing folder, a typo in a number) are shown in
red instead of crashing the script.

Each script describes its boxes with a list of Field(...) and calls:
    values = ask_settings('grab_data.py', FIELDS)
which returns a dict  {key: value}  (folders/files as full paths, numbers as numbers),
or exits if you press Cancel.

Settings are shared between scripts: 'season', 'lag', 'pycali_dir', ... typed in one script's
window are already filled in when the next script's window opens.

Written Oct 2026 for the BRAINS prep pipeline.
"""

import os
import sys
import glob
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox
import brains_tools as bt

FONT_SIZE = 12                     # text size (points) in every BRAINS-prep window and pop-up
WINDOW_FRACTION = 0.6              # every BRAINS-prep window is this fraction of the screen (width and height)
REVIEW_FRACTION = 0.7              # ...except sub_nar.py's review window (plots + range inputs), which is bigger
REVIEW_EXTRA_WIDTH = 355           # ...and that window is this many pixels wider still
REVIEW_EXTRA_HEIGHT = 145          # ...and this many pixels taller
SETTINGS_NAME = 'brains_settings.txt'

# shown at the bottom of the setup window of every script that asks for error methods (m#)
ERROR_METHODS_NOTE = (
    'Error methods (sub_nar.py writes one set of files for each; only the H-beta errors differ):\n'
    '  m0   the spectrum\'s own error only. Used for the earlier BRAINS runs.\n'
    '  m1   m0 + the continuum-fit error, propagated from the least-squares fit\'s covariance matrix.\n'
    '  m2   m0 + the spread of the continuum models from an MCMC of the continuum fit.        '
    '[only if sub_nar.py ran with "Also write m2 and m3"]\n'
    '  m3   m0 + error propagation as m1, with the MCMC\'s covariance matrix.                       '
    '[only if sub_nar.py ran with "Also write m2 and m3"]\n'
    '  m4   m0 + the spread of 100,000 continuum models with the fit parameters drawn within +/- 1 sigma, '
    'independently, although they are strongly correlated, so this OVERestimates the error.\n'
    'TON1187 season 2, total H-beta error / m0:  m1, m2 = 1.00;  m3 = 1.00 (linear continuum) or 1.04 (power law);  '
    'm4 = 1.06 (linear) or about 4.5 (power law).')
# kept in software/ (one folder up from backend_code/)
LAST_OBJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.last_object_folder')
PATH_KINDS = ('dir', 'outdir', 'file')


class Field:
    """One box in the setup window.

    key      name in brains_settings.txt (shared between scripts)
    label    text shown next to the box
    kind     'dir' (must exist), 'outdir' (created if missing), 'file' (must exist),
             'float', 'int', 'text', 'bands' (g/r/i checkboxes), 'bool' (one checkbox),
             'choice' (drop-down list of `options`)
    default  a value, or a function f(values, object_dir) -> value that is recomputed when
             other boxes change (until you type your own value in this box)
    help     short grey hint shown to the right
    remember False = do not save this box in the settings file (e.g. one-off switches)
    check    optional function f(value) -> error message, or None if the value is fine
             (e.g. "this is PyCALI's input file, not its result")
    """

    def __init__(self, key, label, kind='text', default='', help='', remember=True, check=None, options=()):
        self.key, self.label, self.kind = key, label, kind
        self.default, self.help, self.remember, self.check = default, help, remember, check
        self.options = tuple(options)


def _last_object_folder():
    try:
        with open(LAST_OBJECT) as fh:
            return fh.read().strip()
    except OSError:
        return ''


def style_window(root, fraction=None, extra_width=0, extra_height=0):
    """Bigger text (FONT_SIZE pt) for a tkinter window and its pop-ups; optionally a bigger window.

    fraction: size the window to this fraction of the screen (e.g. 0.85) and center it;
              extra_width / extra_height pixels are added to its width / height
              None leaves the size to its contents (used for hidden roots of pop-up questions).
    Call it right after tk.Tk(), before building the widgets.
    """
    for name in ('TkDefaultFont', 'TkTextFont', 'TkFixedFont', 'TkMenuFont', 'TkHeadingFont',
                 'TkCaptionFont', 'TkSmallCaptionFont', 'TkIconFont', 'TkTooltipFont'):
        tkfont.nametofont(name, root=root).configure(size=FONT_SIZE)
    ttk.Style(root).configure('Treeview', rowheight=int(FONT_SIZE * 2.2))
    if fraction:
        sw_, sh_ = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(int(sw_ * fraction) + extra_width, sw_), min(int(sh_ * fraction) + extra_height, sh_)
        root.geometry(f'{w}x{h}+{(sw_ - w) // 2}+{(sh_ - h) // 3}')


def style_plots():
    """Bigger text in matplotlib figures shown by these scripts (not PyCALI's own plots)."""
    import matplotlib
    matplotlib.rcParams.update({'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE, 'axes.labelsize': FONT_SIZE,
                                'legend.fontsize': FONT_SIZE - 2, 'xtick.labelsize': FONT_SIZE - 1,
                                'ytick.labelsize': FONT_SIZE - 1, 'figure.titlesize': FONT_SIZE + 1})


def looks_like_object_folder(folder):
    """True if the folder holds this object's 'parameters' or a flux.lst file."""
    return os.path.isfile(os.path.join(folder, 'parameters')) or bool(glob.glob(os.path.join(folder, 'flux.lst*')))


def _resolve(path, object_dir):
    """Full path for a box value (relative paths are relative to the object folder)."""
    path = os.path.expanduser(path.strip())
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(object_dir, path))


class SetupWindow:
    def __init__(self, title, fields, intro='', notes=''):
        self.fields = fields
        self.result = None
        self.vars, self.auto = {}, {}
        self._updating = False

        self.root = tk.Tk()
        style_window(self.root, fraction=WINDOW_FRACTION)
        self.root.title(f'BRAINS prep -- {title}')
        self.root.protocol('WM_DELETE_WINDOW', self.cancel)
        pad = dict(padx=8, pady=5)

        top = ttk.Frame(self.root, padding=12)
        top.pack(fill=tk.X)
        if intro:
            ttk.Label(top, text=intro, wraplength=1000, justify=tk.LEFT).grid(row=0, column=0, columnspan=4, sticky='w', **pad)
        ttk.Label(top, text='Object folder', font=('TkDefaultFont', FONT_SIZE, 'bold')).grid(row=1, column=0, sticky='w', **pad)
        self.object_var = tk.StringVar(value=_last_object_folder())
        ttk.Entry(top, textvariable=self.object_var, width=42).grid(row=1, column=1, sticky='we', **pad)
        ttk.Button(top, text='Browse...', command=self.browse_object).grid(row=1, column=2, **pad)
        ttk.Button(top, text='Load', command=self.load_object).grid(row=1, column=3, **pad)
        self.object_status = ttk.Label(top, text='', foreground='grey40', wraplength=900, justify=tk.LEFT)
        self.object_status.grid(row=2, column=1, columnspan=3, sticky='w', padx=6)
        top.columnconfigure(1, weight=1)

        ttk.Separator(self.root).pack(fill=tk.X, padx=8)
        body = ttk.Frame(self.root, padding=12)
        body.pack(fill=tk.BOTH, expand=True)
        for row, f in enumerate(fields):
            ttk.Label(body, text=f.label).grid(row=row, column=0, sticky='w', **pad)
            self._make_widget(body, f, row, pad)
            ttk.Label(body, text=f.help, foreground='grey45', wraplength=300, justify=tk.LEFT).grid(
                row=row, column=3, sticky='w', **pad)
        body.columnconfigure(1, weight=1)

        if notes:
            box = ttk.LabelFrame(self.root, text='Notes', padding=8)
            box.pack(fill=tk.X, padx=12)
            ttk.Label(box, text=notes, foreground='grey30', wraplength=1250, justify=tk.LEFT).pack(anchor='w')

        bottom = ttk.Frame(self.root, padding=12)
        bottom.pack(fill=tk.X)
        self.error = ttk.Label(bottom, text='', foreground='red3', wraplength=900, justify=tk.LEFT)
        self.error.pack(side=tk.LEFT)
        ttk.Button(bottom, text='Cancel', command=self.cancel).pack(side=tk.RIGHT, padx=4)
        ttk.Button(bottom, text='Run', command=self.run).pack(side=tk.RIGHT, padx=4)
        self.root.bind('<Return>', lambda e: self.run())

        self.load_object()
        self._fit_height()

    def _fit_height(self):
        """Make the window taller if its contents need more room (up to 90% of the screen),
        so the Run button is never cut off."""
        self.root.update_idletasks()
        need, have = self.root.winfo_reqheight(), self.root.winfo_height()
        if need > have:
            height = min(need + 10, int(self.root.winfo_screenheight() * 0.9))
            self.root.geometry(f'{self.root.winfo_width()}x{height}')

    # ---- widgets
    def _make_widget(self, body, f, row, pad):
        if f.kind == 'bands':
            self.vars[f.key] = {b: tk.BooleanVar() for b in 'gri'}
            box = ttk.Frame(body)
            for b in 'gri':
                ttk.Checkbutton(box, text=f'ZTF {b}', variable=self.vars[f.key][b],
                                command=self.update_derived).pack(side=tk.LEFT, padx=(0, 10))
            box.grid(row=row, column=1, sticky='w', **pad)
            return
        if f.kind == 'bool':
            self.vars[f.key] = tk.BooleanVar()
            ttk.Checkbutton(body, variable=self.vars[f.key]).grid(row=row, column=1, sticky='w', **pad)
            return
        if f.kind == 'choice':
            self.vars[f.key] = tk.StringVar()
            ttk.Combobox(body, textvariable=self.vars[f.key], values=f.options, state='readonly',
                         width=18).grid(row=row, column=1, sticky='w', **pad)
            return
        var = tk.StringVar()
        var.trace_add('write', lambda *a: self.update_derived())
        self.vars[f.key] = var
        ttk.Entry(body, textvariable=var, width=42 if f.kind in PATH_KINDS else 16).grid(
            row=row, column=1, sticky='we' if f.kind in PATH_KINDS else 'w', **pad)
        if f.kind in PATH_KINDS:
            ttk.Button(body, text='Browse...', command=lambda f=f: self.browse(f)).grid(row=row, column=2, **pad)

    def get_raw(self, key):
        var = self.vars[key]
        if isinstance(var, dict):
            return ' '.join(b for b in 'gri' if var[b].get())
        if isinstance(var, tk.BooleanVar):
            return 'yes' if var.get() else 'no'
        return var.get().strip()

    def set_raw(self, f, value):
        var = self.vars[f.key]
        if f.kind == 'bands':
            for b in 'gri':
                var[b].set(b in str(value).split())
        elif f.kind == 'bool':
            var.set(str(value).lower() in ('yes', 'true', '1', 'y'))
        else:
            var.set(str(value))

    # ---- object folder
    def object_dir(self):
        return os.path.normpath(os.path.expanduser(self.object_var.get().strip() or '.'))

    def browse_object(self):
        chosen = filedialog.askdirectory(initialdir=self.object_dir(), title='Choose the object folder')
        if chosen:
            self.object_var.set(chosen)
            self.load_object()

    def load_object(self):
        """Fill every box from the object folder's settings file (or the defaults)."""
        odir = self.object_dir()
        path = os.path.join(odir, SETTINGS_NAME)
        saved = bt.read_settings(path)
        self.saved = saved
        if not os.path.isdir(odir):
            self.object_status.config(text='(folder not found -- choose the folder that holds this object\'s data)',
                                      foreground='red3')
        elif not looks_like_object_folder(odir):
            self.object_status.config(text='CHECK: no "parameters" or flux.lst file here -- is this really the '
                                           'object folder (e.g. example_brains/TON1187)?', foreground='darkorange3')
        elif saved:
            self.object_status.config(text=f'(settings loaded from {path})', foreground='grey40')
        else:
            self.object_status.config(text=f'(no settings yet -- they will be saved to {path})', foreground='grey40')

        self._updating = True
        self.auto = {}
        for f in self.fields:
            if f.remember and f.key in saved:
                self.set_raw(f, saved[f.key])
            elif not callable(f.default):
                self.set_raw(f, f.default)
            else:
                self.set_raw(f, '')
        self._updating = False
        self.update_derived()

    def update_derived(self):
        """Recompute boxes whose default depends on other boxes, unless you typed your own value."""
        if self._updating or not hasattr(self, 'object_status'):
            return
        self._updating = True
        try:
            # settings saved by other scripts count too (e.g. pycali_dir when this window has no such box)
            raw = dict(getattr(self, 'saved', {}))
            raw.update({f.key: self.get_raw(f.key) for f in self.fields})
            for f in self.fields:
                if not callable(f.default):
                    continue
                try:
                    new = f.default(raw, self.object_dir())
                except Exception:
                    continue
                if raw[f.key] in ('', self.auto.get(f.key)):
                    self.set_raw(f, new)
                    raw[f.key] = new
                self.auto[f.key] = new
        finally:
            self._updating = False

    def browse(self, f):
        start = _resolve(self.get_raw(f.key) or '.', self.object_dir())
        if f.kind == 'file':
            chosen = filedialog.askopenfilename(initialdir=os.path.dirname(start), title=f.label)
        else:
            chosen = filedialog.askdirectory(initialdir=start if os.path.isdir(start) else self.object_dir(), title=f.label)
        if chosen:
            self.set_raw(f, os.path.relpath(chosen, self.object_dir()))

    # ---- finish
    def check(self):
        """Convert every box; return (values, errors)."""
        odir = self.object_dir()
        values, errors = {'object_dir': odir}, []
        if not os.path.isdir(odir):
            errors.append(f'Object folder not found: {odir}')
        for f in self.fields:
            raw = self.get_raw(f.key)
            try:
                if f.kind in PATH_KINDS:
                    if not raw:
                        raise ValueError('is empty')
                    path = _resolve(raw, odir)
                    if f.kind == 'dir' and not os.path.isdir(path):
                        raise ValueError(f'folder not found: {path}')
                    if f.kind == 'file' and not os.path.isfile(path):
                        raise ValueError(f'file not found: {path}')
                    values[f.key] = path
                elif f.kind == 'float':
                    values[f.key] = float(raw)
                elif f.kind == 'int':
                    values[f.key] = int(float(raw))
                elif f.kind == 'bands':
                    if not raw:
                        raise ValueError('tick at least one band')
                    values[f.key] = raw.split()
                elif f.kind == 'bool':
                    values[f.key] = raw == 'yes'
                elif f.kind == 'choice':
                    if raw not in f.options:
                        raise ValueError(f'choose one of: {", ".join(f.options)}')
                    values[f.key] = raw
                else:
                    if not raw:
                        raise ValueError('is empty')
                    values[f.key] = raw
                if f.check is not None:
                    problem = f.check(values[f.key])
                    if problem:
                        raise ValueError(problem)
            except ValueError as err:
                msg = str(err)
                if 'could not convert' in msg or 'invalid literal' in msg:
                    msg = f'"{raw}" is not a number'
                errors.append(f'{f.label}: {msg}')
        return values, errors

    def run(self):
        values, errors = self.check()
        if errors:
            self.error.config(text='\n'.join(errors))
            return
        if not looks_like_object_folder(values['object_dir']) and not messagebox.askyesno(
                'Object folder?', f'{values["object_dir"]}\nhas no "parameters" or flux.lst file.\n\n'
                'Settings and outputs will be saved there. Use it anyway?', default=messagebox.NO):
            return
        for f in self.fields:
            if f.kind == 'outdir':
                os.makedirs(values[f.key], exist_ok=True)
        odir = values['object_dir']
        to_save = {}
        for f in self.fields:
            if f.remember:
                raw = self.get_raw(f.key)
                to_save[f.key] = os.path.relpath(_resolve(raw, odir), odir) if f.kind in PATH_KINDS else raw
        bt.write_settings(os.path.join(odir, SETTINGS_NAME), to_save)
        try:
            with open(LAST_OBJECT, 'w') as fh:
                fh.write(odir)
        except OSError:
            pass
        self.result = values
        self.root.destroy()

    def cancel(self):
        self.result = None
        self.root.destroy()


# ---------------------------------------------------------------- boxes shared by several scripts
# (same key = same saved setting, so typing it once fills it in everywhere)

SPECTRA_DIR = Field('spectra_dir', 'Spectra folder', 'dir', '.',
                    'holds the *_combined.txt nights, flux.lst_season#, parameters')
PYCALI_DIR = Field('pycali_dir', 'PyCALI folder', 'outdir', 'pycali', 'season folders with PyCALI input/output')
NAR_SUB_DIR = Field('nar_sub_dir', 'Narrow-line-subtracted folder', 'dir', 'nar_sub', 'season folders from sub_nar.py')
BRAINS_DIR = Field('brains_dir', 'BRAINS folder', 'outdir', 'brains', 'season folders with the BRAINS input files')
INTEGRATED_DIR = Field('integrated_dir', 'Integrated H-beta folder', 'outdir', 'integrated',
                       'season folders with the integrated H-beta light curve')
SEASON = Field('season', 'Season', 'text', 'season1', 'e.g. season2 (uses flux.lst_season2)')
LAG = Field('lag', 'H-beta lag (days)', 'float', '', 'approximate lag, e.g. from the CCF')
PAD = Field('pad', 'Days after last night', 'float', 2, 'continuum kept after the last H-beta night')


def ask_settings(title, fields, intro='', notes=''):
    """Show the setup window; return the dict of values, or exit the script on Cancel."""
    window = SetupWindow(title, fields, intro, notes)
    window.root.mainloop()
    if window.result is None:
        sys.exit('Cancelled.')
    return window.result
