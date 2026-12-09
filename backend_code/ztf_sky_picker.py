"""
ztf_sky_picker.py -- see where every ZTF detection sits on the sky, and choose which ZTF sources to keep.

ZTF gives one "oid" (object ID) per source per field per band. A search around an AGN returns the
galaxy center (often several oids: one per field and band) and sometimes nearby stars, other galaxies,
or off-nucleus parts of the host. Only the galaxy-center oids should go to PyCALI.

The window shows:
  * sky plot      : every detection, as arcsec offsets from the target (north up, east left),
                    on top of a sky image: ZTF's own reference image from IRSA (or, if IRSA fails,
                    Pan-STARRS from STScI, then from CDS); the plot title says which one is shown
  * light curve   : magnitude vs time for the selected source, with all kept same-band data in grey
  * source table  : one row per oid -- band, field, number of points, distance from center, Keep/Drop

Every source starts as Drop (or as you left it last time); you choose what to keep.

Controls (nothing is final until Done):
  click a row or a point on the sky     select that source
  double-click a row / Space / Toggle   switch Keep <-> Drop
  mouse wheel on the sky                zoom in/out around the cursor
  Center / Search area / Wide           jump to that zoom
  click a light-curve point             ring that detection on the sky and show its date, magnitude,
                                        error, band, field, oid and distance
  "Keep only within N arcsec"           reset Keep/Drop by distance
  Done                                  use the current choice (also saved to the keep file)
  Cancel / close window                 stop without choosing

Use from another script:
    from ztf_sky_picker import pick_sources
    keep_oids = pick_sources(df, ra, dec, radius_arcsec, keep_file='ztf_keep.txt')
Standalone, on a saved IRSA csv:
    python backend_code/ztf_sky_picker.py ztf_raw.csv 153.26326 35.85662 --radius 5   (from software/)

Written Oct 2026 for the BRAINS prep pipeline.
"""

import io
import os
import argparse
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.image as mpimg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import setup_window as sw

sw.style_plots()

BAND = {'zg': 'g', 'zr': 'r', 'zi': 'i'}
MARKER = {'zg': 'o', 'zr': 's', 'zi': '^'}
DEFAULT_KEEP_WITHIN = 1.5      # arcsec; pre-filled in the "Keep only within" box (only used if you press Apply)
CLICK_PIXELS = 8               # how close (screen pixels) a click must be to a point to pick it


# ---------------------------------------------------------------- data helpers

def sky_offsets(ra, dec, ra0, dec0):
    """Offsets in arcsec from (ra0, dec0): x positive to the east, y positive to the north."""
    x = (np.asarray(ra) - ra0) * np.cos(np.radians(dec0)) * 3600
    y = (np.asarray(dec) - dec0) * 3600
    return x, y


def summarize_sources(df, ra0, dec0):
    """One row per oid: band, field, n points, median offsets, distance from target, median mag."""
    x, y = sky_offsets(df['ra'], df['dec'], ra0, dec0)
    table = df.assign(x=x, y=y).groupby('oid').agg(
        band=('filtercode', 'first'), field=('field', 'first'), n=('mag', 'size'),
        x=('x', 'median'), y=('y', 'median'), mag=('mag', 'median'))
    table['dist'] = np.hypot(table['x'], table['y'])
    return table.sort_values(['dist', 'band'])


# ---------------------------------------------------------------- background sky image
# Tried in this order; the first that works is shown, and the plot title says which one it was.
#   1. IRSA: ZTF's own reference image (band and field of the detection nearest the target), turned north-up
#   2. STScI: Pan-STARRS colour image
#   3. CDS hips2fits: Pan-STARRS colour image (the original source; down whenever CDS/SIMBAD is down)

def _download(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def _north_up_grid(ra, dec, fov_arcsec, npix):
    """RA, Dec of an npix x npix grid covering fov_arcsec: row 0 = north edge, column 0 = east edge."""
    half = fov_arcsec / 2
    x, y = np.meshgrid(np.linspace(half, -half, npix), np.linspace(half, -half, npix))
    return ra + x / 3600 / np.cos(np.radians(dec)), dec + y / 3600


def _stretch(image):
    """Grey-scale display values 0..1 (asinh stretch between the 1st and 99.5th percentile)."""
    lo, hi = np.nanpercentile(image, (1, 99.5))
    scaled = np.clip((image - lo) / (hi - lo), 0, 1)
    gray = np.nan_to_num(np.arcsinh(10 * scaled) / np.arcsinh(10))
    return np.dstack([gray] * 3)


def image_irsa_ztf(ra, dec, fov_arcsec, npix, df):
    """ZTF reference image from IRSA for the field/CCD/quadrant/band of the detection nearest the target."""
    import warnings
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    x, y = sky_offsets(df['ra'], df['dec'], ra, dec)
    d = df.iloc[int(np.argmin(np.hypot(x, y)))]
    as_int = lambda v: int(str(v), 16) if str(v).startswith('0x') else int(float(v))   # IRSA writes ccdid/qid as hex
    field, ccd, quad, filt = as_int(d['field']), as_int(d['ccdid']), as_int(d['qid']), d['filtercode']
    url = (f'https://irsa.ipac.caltech.edu/ibe/data/ztf/products/ref/{field // 1000:03d}/field{field:06d}/{filt}/'
           f'ccd{ccd:02d}/q{quad}/ztf_{field:06d}_{filt}_c{ccd:02d}_q{quad}_refimg.fits'
           f'?center={ra},{dec}&size={1.5 * fov_arcsec:.0f}arcsec&gzip=false')   # 1.5x: room to rotate
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hdu = fits.open(io.BytesIO(_download(url)))[0]
        wcs = WCS(hdu.header)
    grid_ra, grid_dec = _north_up_grid(ra, dec, fov_arcsec, npix)
    px, py = wcs.world_to_pixel_values(grid_ra, grid_dec)           # the reference image is rotated on the sky
    image = map_coordinates(hdu.data.astype(float), [py, px], order=1, cval=np.nan)
    return _stretch(image), f'ZTF {BAND.get(filt, filt)} reference image, field {field} (IRSA)'


def image_stsci_ps1(ra, dec, fov_arcsec, npix, df=None):
    """Pan-STARRS g/r/i colour image from the STScI cutout service (north up, east left)."""
    lines = _download(f'https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra={ra}&dec={dec}&filters=gri').decode().split('\n')
    head = lines[0].split()
    files = {row[head.index('filter')]: row[head.index('filename')] for row in (l.split() for l in lines[1:]) if row}
    params = dict(red=files['i'], green=files['r'], blue=files['g'], ra=ra, dec=dec, size=int(fov_arcsec / 0.25),
                  output_size=npix, format='jpg', autoscale=99.5, asinh='true')
    jpg = _download('https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?' + urllib.parse.urlencode(params))
    return mpimg.imread(io.BytesIO(jpg), format='jpg'), 'Pan-STARRS colour image (STScI)'


def image_cds_ps1(ra, dec, fov_arcsec, npix, df=None):
    """Pan-STARRS colour image from the CDS hips2fits service (north up, east left)."""
    params = dict(hips='CDS/P/PanSTARRS/DR1/color-z-zg-g', width=npix, height=npix,
                  fov=fov_arcsec / 3600, projection='TAN', coordsys='icrs', ra=ra, dec=dec, format='jpg')
    jpg = _download('https://alasky.cds.unistra.fr/hips-image-services/hips2fits?' + urllib.parse.urlencode(params))
    return mpimg.imread(io.BytesIO(jpg), format='jpg'), 'Pan-STARRS colour image (CDS)'


def fetch_sky_image(ra, dec, fov_arcsec, npix, df):
    """(image, description) from the first source that works, or (None, 'no background image')."""
    for source in (image_irsa_ztf, image_stsci_ps1, image_cds_ps1):
        try:
            return source(ra, dec, fov_arcsec, npix, df)
        except Exception as err:
            print(f'(sky image: {source.__name__} failed: {err})')
    return None, 'no background image (IRSA, STScI and CDS all failed)'


def read_keep_file(path):
    """{oid: True/False} from a keep file, or {} if there is none.

    Lines are  'oid keep|drop ...'. Older files with only oids (no keep/drop word) mean keep.
    """
    if not path or not os.path.isfile(path):
        return {}
    choice = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts or line.startswith('#'):
                continue
            choice[int(parts[0])] = not (len(parts) > 1 and parts[1].lower() == 'drop')
    return choice


def write_keep_file(path, table, keep):
    """Save Keep/Drop for every source shown, so the next run starts from the same choice."""
    with open(path, 'w') as fh:
        fh.write('# ZTF sources chosen in ztf_sky_picker.py:  oid  keep/drop  band  field  distance_arcsec\n')
        for oid, row in table.iterrows():
            word = 'keep' if oid in keep else 'drop'
            fh.write(f"{oid}  {word}  {BAND.get(row['band'], row['band'])}  {row['field']}  {row['dist']:.2f}\n")


def describe(row, dist):
    """Text shown when a light-curve point is clicked."""
    return (f"oid {row['oid']}  ({BAND.get(row['filtercode'], '?')}-band, field {row['field']})\n"
            f"MJD {row['mjd']:.4f}\n"
            f"mag {row['mag']:.3f} +/- {row['magerr']:.3f}\n"
            f"{dist:.2f}\" from target,  catflags {row['catflags']}")


# ---------------------------------------------------------------- the window

class SkyPicker:
    """tkinter window for choosing ZTF sources. Call .run() to show it; returns the kept oids or None."""

    def __init__(self, df, ra0, dec0, radius, keep, title='ZTF sky picker'):
        self.ra0, self.dec0, self.radius = ra0, dec0, radius
        self.table = summarize_sources(df, ra0, dec0)
        self.keep = set(keep)
        self.selected = None          # oid shown in the light curve
        self.marked = None            # one detection (row label) ringed on the sky
        self.result = None
        x, y = sky_offsets(df['ra'], df['dec'], ra0, dec0)
        self.df = df.assign(x=x, y=y, dist=np.hypot(x, y)).reset_index(drop=True)
        self.lc_rows = np.array([], dtype=int)      # rows currently drawn in the light curve

        colors = matplotlib.colormaps['tab10'].colors
        self.color = {oid: colors[i % len(colors)] for i, oid in enumerate(self.table.index)}

        # zoom levels (half-widths in arcsec)
        center = self.table['dist'][self.table['dist'] <= DEFAULT_KEEP_WITHIN]
        self.views = {
            'center': max(2.0, 1.5 * (center.max() if len(center) else 1.0)),
            'search': max(radius, self.table['dist'].max()) * 1.15,
        }
        self.views['wide'] = max(3 * self.views['search'], 30.0)
        self.limits = None

        self.root = tk.Tk()
        sw.style_window(self.root, fraction=sw.WINDOW_FRACTION)
        self.root.title(title)
        self.root.protocol('WM_DELETE_WINDOW', self.cancel)
        # bottom rows first, so the plots get whatever height is left (packed last, rows would be cut off)
        self._build_buttons()
        self._build_table()
        self._build_plots()

        print('Downloading the background sky image (IRSA ZTF reference image)...')
        w, s = self.views['wide'], self.views['search']
        self.image_wide, self.image_source = fetch_sky_image(ra0, dec0, 2 * w, 800, self.df)
        self.image_sharp, _ = fetch_sky_image(ra0, dec0, 2 * s, 800, self.df)
        self.set_view('search')

    # ---- layout
    def _build_plots(self):
        self.fig = Figure(figsize=(8, 3.6))
        self.ax_sky = self.fig.add_subplot(1, 2, 1)
        self.ax_lc = self.fig.add_subplot(1, 2, 2)
        self.fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.92, wspace=0.25)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, self.root).update()
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)

    def _build_table(self):
        frame = ttk.Frame(self.root)
        frame.pack(side=tk.BOTTOM, fill=tk.X, padx=6)
        cols = ('keep', 'oid', 'band', 'field', 'n', 'dist', 'mag')
        heads = ('Keep?', 'oid', 'band', 'field', 'points', 'distance (")', 'median mag')
        self.tree = ttk.Treeview(frame, columns=cols, show='headings', height=8, selectmode='browse')
        for c, h in zip(cols, heads):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=190 if c == 'oid' else 110, anchor=tk.CENTER)
        scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.tag_configure('drop', foreground='grey55')
        for oid, row in self.table.iterrows():
            self.tree.insert('', tk.END, iid=str(oid), values=self._row_values(oid, row))
        self.tree.bind('<<TreeviewSelect>>', self.on_row_select)
        self.tree.bind('<Double-1>', lambda e: self.toggle())
        self.root.bind('<space>', lambda e: self.toggle())

    def _build_buttons(self):
        zoom = ttk.Frame(self.root)
        ttk.Label(zoom, text='Sky zoom (or mouse wheel):').pack(side=tk.LEFT)
        ttk.Button(zoom, text='Center', command=lambda: self.set_view('center')).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom, text='Search area', command=lambda: self.set_view('search')).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom, text='Wide', command=lambda: self.set_view('wide')).pack(side=tk.LEFT, padx=2)
        # own row, fixed width, so a long details line can never resize the window
        self.info = ttk.Label(self.root, text='click a light-curve point for its details', foreground='grey40',
                              width=90, anchor='w')

        bar = ttk.Frame(self.root)
        ttk.Button(bar, text='Keep', command=lambda: self.set_selected(True)).pack(side=tk.LEFT)
        ttk.Button(bar, text='Drop', command=lambda: self.set_selected(False)).pack(side=tk.LEFT)
        ttk.Button(bar, text='Toggle (Space)', command=self.toggle).pack(side=tk.LEFT, padx=(0, 20))
        ttk.Label(bar, text='Keep only within').pack(side=tk.LEFT)
        self.within = tk.StringVar(value=str(DEFAULT_KEEP_WITHIN))
        ttk.Entry(bar, textvariable=self.within, width=5).pack(side=tk.LEFT)
        ttk.Label(bar, text='arcsec').pack(side=tk.LEFT)
        ttk.Button(bar, text='Apply', command=self.keep_within).pack(side=tk.LEFT, padx=(4, 20))
        self.status = ttk.Label(bar, text='')
        self.status.pack(side=tk.LEFT)
        ttk.Button(bar, text='Cancel', command=self.cancel).pack(side=tk.RIGHT)
        ttk.Button(bar, text='Done', command=self.done).pack(side=tk.RIGHT, padx=4)
        bar.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=6)            # bottom-most row
        self.info.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(4, 0))
        zoom.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=(6, 0))

    def _row_values(self, oid, row):
        return ('Keep' if oid in self.keep else 'drop', oid, BAND.get(row['band'], row['band']),
                row['field'], row['n'], f"{row['dist']:.2f}", f"{row['mag']:.2f}")

    # ---- Keep / Drop
    def set_selected(self, keep):
        if self.selected is None:
            return
        (self.keep.add if keep else self.keep.discard)(self.selected)
        self.redraw()

    def toggle(self):
        if self.selected is not None:
            self.set_selected(self.selected not in self.keep)

    def keep_within(self):
        try:
            limit = float(self.within.get())
        except ValueError:
            messagebox.showwarning('Not a number', f'"{self.within.get()}" is not a number of arcsec.')
            return
        self.keep = set(self.table.index[self.table['dist'] <= limit])
        self.redraw()

    def done(self):
        if not self.keep and not messagebox.askyesno('Nothing kept', 'No sources are marked Keep. Finish anyway?'):
            return
        self.result = sorted(self.keep)
        self.root.destroy()

    def cancel(self):
        if messagebox.askyesno('Cancel', 'Close without choosing any sources?'):
            self.result = None
            self.root.destroy()

    # ---- zoom
    def set_view(self, name):
        h = self.views[name]
        self.limits = ((h, -h), (-h, h))          # east to the left, as on the sky
        self.redraw()

    def on_scroll(self, event):
        """Mouse wheel on the sky plot: zoom in (up) or out (down), keeping the point under the cursor fixed."""
        if event.inaxes is not self.ax_sky:
            return
        scale = 1 / 1.3 if event.button == 'up' else 1.3
        (x0, x1), (y0, y1) = self.ax_sky.get_xlim(), self.ax_sky.get_ylim()
        cx, cy = event.xdata, event.ydata
        self.limits = ((cx + (x0 - cx) * scale, cx + (x1 - cx) * scale),
                       (cy + (y0 - cy) * scale, cy + (y1 - cy) * scale))
        self.ax_sky.set_xlim(self.limits[0])
        self.ax_sky.set_ylim(self.limits[1])
        self.canvas.draw_idle()

    # ---- mouse
    def nearest(self, ax, rows, xcol, ycol, event):
        """Row label of the plotted point nearest the mouse (within CLICK_PIXELS), or None."""
        if len(rows) == 0:
            return None
        pts = ax.transData.transform(np.column_stack([self.df.loc[rows, xcol], self.df.loc[rows, ycol]]))
        d = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
        i = int(np.argmin(d))
        return rows[i] if d[i] <= CLICK_PIXELS else None

    def point_under_mouse(self, event):
        if event.inaxes is self.ax_sky:
            return self.nearest(self.ax_sky, self.df.index.to_numpy(), 'x', 'y', event)
        if event.inaxes is self.ax_lc:
            return self.nearest(self.ax_lc, self.lc_rows, 'mjd', 'mag', event)
        return None

    def show_details(self, row):
        """Put one detection's details in the line next to the zoom buttons."""
        self.info.config(text=describe(self.df.loc[row], self.df.loc[row, 'dist']).replace('\n', '   |   '))

    def on_click(self, event):
        """Sky: select that point's source. Light curve: ring that detection on the sky."""
        if self.canvas.toolbar.mode:          # zoom/pan tool active
            return
        row = self.point_under_mouse(event)
        if event.inaxes is self.ax_sky:
            if row is None:                    # no point under the mouse: take the nearest detection anyway
                d = np.hypot(self.df['x'] - event.xdata, self.df['y'] - event.ydata)
                row = int(np.argmin(d))
            oid = str(int(self.df.loc[row, 'oid']))
            self.tree.selection_set(oid)
            self.tree.see(oid)
        elif event.inaxes is self.ax_lc and row is not None:
            self.marked = row
            self.show_details(row)
            self.redraw()

    def on_row_select(self, event=None):
        sel = self.tree.selection()
        self.selected = int(sel[0]) if sel else None
        self.marked = None
        self.redraw()

    # ---- drawing
    def refresh_rows(self):
        for oid, row in self.table.iterrows():
            self.tree.item(str(oid), values=self._row_values(oid, row),
                           tags=() if oid in self.keep else ('drop',))
        bands = sorted({BAND.get(self.table.loc[o, 'band'], '?') for o in self.keep})
        self.status.config(text=f'{len(self.keep)} of {len(self.table)} sources kept  '
                                f'(bands: {", ".join(bands) or "none"})')

    def redraw(self):
        self.refresh_rows()
        self.draw_sky()
        self.draw_lightcurve()
        self.canvas.draw_idle()

    def draw_sky(self):
        ax = self.ax_sky
        ax.clear()
        for image, h in ((self.image_wide, self.views['wide']), (self.image_sharp, self.views['search'])):
            if image is not None:
                ax.imshow(image, extent=[h, -h, -h, h], origin='upper')
        for oid, group in self.df.groupby('oid'):
            kept = oid in self.keep
            ax.scatter(group['x'], group['y'], s=10 if kept else 5,
                       marker=MARKER.get(group['filtercode'].iloc[0], 'o'),
                       color=self.color[oid] if kept else 'white',
                       edgecolors='k' if oid == self.selected else 'none',
                       linewidths=0.6, alpha=0.9 if kept else 0.5, zorder=3 if kept else 2)
        if self.marked is not None:
            ax.plot(self.df.loc[self.marked, 'x'], self.df.loc[self.marked, 'y'], 'o', mfc='none',
                    mec='cyan', ms=14, mew=2, zorder=5)
        ax.add_patch(Circle((0, 0), self.radius, fill=False, ls='--', color='yellow', lw=1))
        ax.plot(0, 0, '+', color='red', ms=14, mew=1.5, zorder=4)
        ax.set_xlim(self.limits[0])
        ax.set_ylim(self.limits[1])
        ax.set_aspect('equal')
        ax.set_xlabel('east offset (arcsec)')
        ax.set_ylabel('north offset (arcsec)')
        ax.set_title(f'colour = kept, white = dropped, red + = target\nbackground: {self.image_source}')

    def draw_lightcurve(self):
        ax = self.ax_lc
        ax.clear()
        self.lc_rows = np.array([], dtype=int)
        if self.selected is None:
            ax.text(0.5, 0.5, 'click a source (table or sky)\nto see its light curve',
                    ha='center', va='center', transform=ax.transAxes, color='grey')
            return
        row = self.table.loc[self.selected]
        same_band = self.df[(self.df['filtercode'] == row['band']) & self.df['oid'].isin(self.keep)
                            & (self.df['oid'] != self.selected)]
        mine = self.df[self.df['oid'] == self.selected]
        ax.plot(same_band['mjd'], same_band['mag'], '.', color='0.8', ms=3,
                label=f'other kept {BAND.get(row["band"])}-band')
        ax.errorbar(mine['mjd'], mine['mag'], yerr=mine['magerr'], fmt='.', ms=4,
                    color=self.color[self.selected], label=f'oid {self.selected}')
        if self.marked is not None:
            ax.plot(self.df.loc[self.marked, 'mjd'], self.df.loc[self.marked, 'mag'], 'o', mfc='none',
                    mec='cyan', ms=12, mew=2, zorder=5)
        self.lc_rows = np.concatenate([mine.index.to_numpy(), same_band.index.to_numpy()])
        ax.invert_yaxis()
        ax.set_xlabel('MJD')
        ax.set_ylabel('mag')
        ax.set_title(f'{BAND.get(row["band"])}-band, field {row["field"]}, {row["dist"]:.2f}" from target, '
                     f'{"KEEP" if self.selected in self.keep else "drop"}   (click a point to find it on the sky)',
                     )
        ax.legend()

    def run(self):
        self.root.mainloop()
        return self.result


# ---------------------------------------------------------------- entry points

def pick_sources(df, ra, dec, radius, keep_file=None, title='ZTF sky picker'):
    """Show the picker; return the list of kept oids (None if cancelled).

    Nothing is kept automatically: each source starts as you saved it in keep_file last time,
    and sources not in that file (a new object, or a band you did not use before) start as Drop.
    Keep/Drop for every source shown is written back to keep_file.
    """
    table = summarize_sources(df, ra, dec)
    saved = read_keep_file(keep_file)
    start = {oid for oid in table.index if saved.get(oid, False)}
    keep = SkyPicker(df, ra, dec, radius, start, title).run()
    if keep is not None and keep_file:
        old = saved.copy()
        old.update({oid: oid in keep for oid in table.index})       # remember sources from other bands too
        write_keep_file(keep_file, table, keep)
        with open(keep_file, 'a') as fh:
            for oid, kept in old.items():
                if oid not in table.index:
                    fh.write(f"{oid}  {'keep' if kept else 'drop'}  (not shown this time)\n")
        print(f'saved choice to {keep_file}')
    return keep


def main():
    parser = argparse.ArgumentParser(description='Choose which ZTF sources (oids) to keep.')
    parser.add_argument('csv', help='IRSA ZTF light-curve csv')
    parser.add_argument('ra', type=float, help='target RA (deg)')
    parser.add_argument('dec', type=float, help='target Dec (deg)')
    parser.add_argument('--radius', type=float, default=5, help='search radius to draw (arcsec)')
    parser.add_argument('--keep-file', default=None, help='file to read/write the choice (default: <csv>_keep.txt)')
    arg = parser.parse_args()
    keep_file = arg.keep_file or os.path.splitext(arg.csv)[0] + '_keep.txt'
    keep = pick_sources(pd.read_csv(arg.csv), arg.ra, arg.dec, arg.radius, keep_file)
    print('kept oids:', keep)


if __name__ == '__main__':
    main()
