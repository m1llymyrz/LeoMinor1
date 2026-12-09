# BRAINS prep pipeline: from WIRO spectra to BRAINS input files

These scripts take one season of WIRO spectra of an AGN and make everything BRAINS needs:

- the **H-beta line file**: narrow lines removed, observed frame
- the **continuum light curve**: WIRO 5100 Å + ZTF, intercalibrated with PyCALI

They also measure the H-beta **CCF lag**, whole line and velocity-resolved, so you can compare BRAINS against it.

The scripts were rewritten in Oct–Dec 2026 from Thea Zastrocky's and Aidan Ferguson's originals.
The originals are in `old_code/`.

All times in the output files are **JD − 2457000**.

---

## 1. Before you start

### Python environment
You need one Python environment with:

- `numpy`, `scipy`, `pandas`, `matplotlib`, `astropy`, `lmfit`
- `tkinter`, for the windows
- **PyCALI**, Yan-Rong Li's package (installed as `pycali`), plus a copy of its source folder.
  `run_pycali.py` runs that folder's `plot_for_cali.py`, unchanged, to make the PyCALI plots.

The commands below just say `python`. Use your environment's Python, for example `~/research/TON1187_env/bin/python`.

### The object folder
Make one folder per object, next to `software/`, e.g. `example_brains/TON1187/`. It must contain:

| File | What it is |
|---|---|
| `<YYYYMMDD>_combined.txt` | one combined WIRO spectrum per night (observed frame) |
| `flux.lst_<season>` | the season's nights: name, JD, f5100, ef5100, fHβ, efHβ, … (e.g. `flux.lst_season2`) |
| `parameters` | redshift `z` and the wavelength windows (continuum, H-beta, [OIII], …) |
| `<object>_lambda.txt` | Milky Way extinction factor vs wavelength (from the REU MW dust code) |

You will also need the object's **RA/Dec** in degrees (e.g. from NED) and a rough **H-beta lag** in days.

Every script makes its own subfolders (`nar_sub/`, `pycali/`, `brains/`, `integrated/`, `ccf/`, `brains_input/`), each with one folder per season inside.

### How to run a script
Always run the scripts **from inside `software/`**.

**Easiest:** run the script with no arguments. A **setup window** opens:
1. Choose the object folder.
2. Check the boxes and press **Run**.

Your answers are saved in `<object folder>/brains_settings.txt`, so the next script's window is already filled in. Typing mistakes show in red instead of crashing the script.

**Command line:** every script except `ccf_lags.py` also takes arguments. The command-line examples below use TON1187, season 2.

---

## 2. Run order

```
1. sub_nar.py            spectra       -> narrow lines removed       (nar_sub/)
2. grab_data.py          WIRO + ZTF    -> PyCALI input file          (pycali/)
3. run_pycali.py         PyCALI        -> calibrated continuum       (pycali/.../pycali_results/)
4. create_cont_dynmod.py calibrated    -> BRAINS continuum file      (brains/)
5. brains_and_int_hb.py  nar_sub       -> BRAINS line file + integrated H-beta  (brains/, integrated/)
6. plot_cont_hb_fluxes.py (check)      -> continuum vs H-beta plot   (integrated/)
7. ccf_lags.py           continuum + H-beta -> CCF lags              (ccf/)
8. make_brains_input.py  BRAINS files + templates -> run folders    (brains_input/<season>/model<N>/)
   ... run BRAINS on the cluster, copy its data/ results back into the run folder ...
9. after_brains/analyze_brains.py  BRAINS results + CCF -> mass, lag, checks  (after_brains/)
```

Step 1 is independent of steps 2–4, so you can do it first or last, but it must be done before step 5.

If you change something early, rerun **every later step** that uses its output. For example, a new `grab_data.py` run means rerunning steps 3, 4, 5, 6 and 7.

---

## 3. The steps

### Step 1: `sub_nar.py`: remove the narrow lines
For each night, the script:
1. corrects the spectrum for Milky Way extinction
2. shifts it to the rest frame
3. fits and subtracts [OIII] 5007 and 4959, then the AGN continuum, then narrow H-beta

You check every fit in a **review window**:
1. Set the fit ranges on the season-mean spectrum first: drag on the plot or type them in.
2. Press **Use these ranges for all nights**.
3. Go through the nights and **Accept** each one. You can go back and redo any night.
4. Press **Finish** when all nights are accepted.

Progress is saved as you go, so you can stop and come back.

```
python sub_nar.py
python sub_nar.py ../TON1187/ ../TON1187/nar_sub/ season2 --lambda-file ../TON1187/ton1187_lambda.txt   # add --mcmc for m2, m3
```
Writes in `nar_sub/<season>/`:
- `<night>_combined.txt.nar_sub_m0` / `_m1` / `_m4` (and `_m2` / `_m3` with the MCMC switch): rest-frame spectra, one per error method (see below). m0 is the one used for BRAINS so far.
- `nar_sub_combined.txt_<season>_m#`: the lists of those files.
- `<date>_sub.pdf`: each accepted fit.
- `sub_nar_progress.txt`: your ranges and the status of each night.

**Error methods (m0 to m4).** sub_nar.py writes each night once per error method. The flux is the same in every file; only the H-beta errors differ. m2 and m3 are made only if you tick **"Also write m2 and m3 (MCMC)"** in the setup window, or add `--mcmc`. They take an MCMC per night when you accept it, a few seconds each. Steps 5–7 ask which methods to use, and their setup windows explain them in a "Notes" box at the bottom.

| | Added to the spectrum's own error | Total H-beta error / m0, TON1187 s2 (linear / power-law continuum) |
|---|---|---|
| **m0** | nothing. Used for the earlier BRAINS runs. | 1 |
| **m1** | continuum-fit error, propagated from the least-squares fit's covariance matrix | 1.00 / 1.00 |
| **m2** | spread of the continuum models from an MCMC of the continuum fit | 1.00 / 1.00 |
| **m3** | propagation as in m1, with the MCMC's covariance matrix | 1.00 / 1.04 |
| **m4** | spread of 100,000 continuum models, each fit parameter drawn within ±1σ **independently**. The parameters are strongly correlated, so this **overestimates** the error. | 1.06 / about 4.5 |

### Step 2: `grab_data.py`: build the PyCALI input (WIRO + ZTF)
The script:
1. Downloads every ZTF detection near the target from IRSA. The download is saved as `ztf_raw.csv` and reused next time.
2. Keeps the bands you choose and a time window before and during the season.
3. Opens the **ZTF sky picker**: an image of the galaxy with every ZTF source on it. **Keep only the sources at the galaxy center**, then press **Done**.
4. Converts the kept ZTF magnitudes to flux with PyCALI's own `pycali.convert_ztf`:
   - keeps only points with `catflags == 0` and `magerr <= 0.079`
   - keeps **every exposure**, with no nightly averaging
   - merges all kept sources of a band into **one** data set (`ZTF_r`, …)

WIRO always comes first in the file, so it is PyCALI's reference.

```
python grab_data.py
python grab_data.py ../TON1187/ ../TON1187/pycali/ season2 --ra 153.26326 --dec 35.85662 --lag 40 --bands r
```

<img src="readme_images/grabdatasetup.png" alt="grab_data.py setup window" width="700">

Writes in `pycali/<season>/`:
- `ztf_raw.csv`: the IRSA download. Use `--refresh`, or tick "Download ZTF again", to get a new one.
- `ztf_keep.txt`: your Keep/Drop choices in the picker; the next run starts from them.
- `ztf_per_source/ztf_kept.csv`: exactly what went into `convert_ztf`.
- **`<season>_cont_combined.txt`**: the PyCALI input file.

You can also open the sky picker on its own:
```
python backend_code/ztf_sky_picker.py ../TON1187/pycali/season2/ztf_raw.csv 153.26326 35.85662 --radius 5
```

<img src="readme_images/grabdata.png" alt="ZTF sky picker: sources on the sky (left), light curve (right), Keep/Drop table (bottom)" width="700">


### Step 3: `run_pycali.py`: intercalibrate with PyCALI
1. **Pass 1:** runs PyCALI on the input file. Then Yan-Rong's `plot_for_cali.py` makes `PyCALI_results.pdf`.
2. **Outlier check:** counts the points more than 3 sigma from the reconstruction. If there are any, PyCALI's own `remove_outliers` plot opens in a window. It shows the outliers as **red stars**: on the light curve, per data set, and in the residuals. It is also saved as `<name>_outliers.pdf`. A second later, a pop-up asks whether to remove them. The plot stays open while you answer.
3. **Pass 2:** runs only if you removed points. It runs PyCALI again on the cleaned file.

At the end, **one** `PyCALI_results.pdf` opens: pass 2's if you removed outliers, otherwise pass 1's.

Look at `PyCALI_results.pdf`: the band around the reconstruction should widen ("bubble") in the gaps between data.

```
python run_pycali.py
python run_pycali.py ../TON1187/pycali/season2/season2_cont_combined.txt
```

<img src="readme_images/pycalisetup.png" alt="run_pycali.py setup window" width="700">

Options: `--dev 3` (outlier threshold in sigma), `--nmcmc 10000` (MCMC steps), `--plot-script <path to plot_for_cali.py>`.

Writes in `pycali/<season>/pycali_results/`:
- `pass1/`: and `pass2/` if outliers were removed. Each holds the `*_cali`, `*_recon` and `*_sort` files, `PyCALI_results.pdf` and `param.txt`. `pass1/` also has `<name>_outliers.pdf` and `<name>_new.txt` (the data with outliers removed) when outliers were found.
- **`<season>_cont_combined_final.txt_cali`**: the calibrated light curve for the next step.

The outlier plot, with the question about removing the outliers:

<img src="readme_images/pycalioutleirs.png" alt="PyCALI outlier plot (outliers as red stars) with the remove-outliers pop-up" width="600">


### Step 4: `create_cont_dynmod.py`: BRAINS continuum file
The script cuts the calibrated light curve to a window. The window runs from `factor × lag` days before the first H-beta night (factor 1.4 by default) to a few days after the last night. It is moved earlier if too few days inside it have data.

```
python create_cont_dynmod.py
python create_cont_dynmod.py ../TON1187/pycali/season2/pycali_results/season2_cont_combined_final.txt_cali ../TON1187/flux.lst_season2 ../TON1187/brains/ season2 --lag 40
```

<img src="readme_images/brainscontsetup.png" alt="create_cont_dynmod.py setup window" width="700">

Options: `--factor 1.4`, `--pad 2`.

Writes in `brains/<season>/`:
- **`cont_dynmod_from_all_season_<season>_time_delay_checked.txt`**: this is the file to give BRAINS.
- `cont_dynmod_from_all_season_<season>_unchecked_time_delay.txt`: the same window, without the data check.
- `cont_dynmod_with_surveys_<season>.txt`: the whole calibrated light curve.
- a `.log` file and a `.png` plot.

<img src="readme_images/contplot.png" alt="BRAINS continuum: the checked window and the data given to BRAINS; red lines are the H-beta nights" width="700">


### Step 5: `brains_and_int_hb.py`: BRAINS line file + integrated H-beta
For each night and error method, the script:
1. takes the narrow-line-subtracted spectrum from step 1
2. removes a straight-line continuum under H-beta
3. writes the H-beta profile in the **observed frame** for BRAINS
4. sums the profile in the rest frame to get the integrated H-beta light curve

```
python brains_and_int_hb.py
python brains_and_int_hb.py ../TON1187/ ../TON1187/nar_sub/ ../TON1187/brains/ ../TON1187/integrated/ season2 -em m0 m1 m4
```

<img src="readme_images/brainsprepsetup.png" alt="brains_and_int_hb.py setup window, with the error-method notes" width="700">

Writes:
- **`brains/<season>/brains_hb_<season>.txt_m#`**: the BRAINS line file.
- `integrated/<season>/integrated_<season>_hb.txt_m#`: integrated H-beta (time, flux, err).
- `integrated/<season>/cmdoutput_brains_and_int_<season>.txt_m#`: log.

### Step 6: `plot_cont_hb_fluxes.py`: look at continuum vs H-beta (check)
This opens one viewer window:
- **Left:** a list of error methods (m0, m1, m4), each with the mean fractional variability (MFV) of H-beta and of the continuum, and their ratio.
- **Right:** the plots for the method you click: continuum, H-beta, both overlaid, and both divided by their mean.

By default it plots the time-delay-checked continuum from step 4. You can choose another continuum file in the setup window, or with `--cont unchecked` or `--cont surveys`.

```
python plot_cont_hb_fluxes.py
python plot_cont_hb_fluxes.py ../TON1187/brains/ ../TON1187/integrated/ season2 -em m0 m1 m4
```

<img src="readme_images/plotemceesetup.png" alt="plot_cont_hb_fluxes.py setup window" width="700">

Writes in `integrated/<season>/`:
- `lightcurve_plot_all_season_<season>_time_delay_checked_err_m#.pdf`: one per error method.
- `cmdoutput_plot_cont_hb_<season>_time_delay_checked`: the MFV numbers.

<img src="readme_images/emceeresult.png" alt="plot_cont_hb_fluxes.py viewer: MFV per error method (left), continuum and H-beta plots (right)" width="700">


### Step 7: `ccf_lags.py`: CCF lags (whole line and velocity bins)
The script uses pyCCF (`PYCCF.py`, unchanged) with the REU settings.

- **Whole line:** the BRAINS continuum (step 4) against integrated H-beta (step 5).
- **Velocity bins (optional):** H-beta is split into velocity bins, either equal-width (`eqwidth`) or equal RMS flux (`eqflux`). The script then measures a lag per bin. Zero velocity is the narrow-H-beta position fitted in step 1, or a wavelength you type in.

This script runs from the setup window only:
```
python ccf_lags.py
```

<img src="readme_images/ccflagssetup.png" alt="ccf_lags.py setup window" width="700">

Writes in `ccf/<season>/`:
- `ccf_whole_line_m#.txt` / `.png`
- `ccf_whole_line_m#_centroids.txt`: every Monte Carlo centroid lag, used by step 9 for the CCF mass
- `velocity_lags_<scheme>_m#.txt`
- `lc_bin<k>_<scheme>_m#.txt`
- `velocity_lags_m#.png`

<img src="readme_images/ccfresult1.png" alt="Whole-line CCF: light curves, CCF, and lag distributions" width="700">

<img src="readme_images/vdbresult.png" alt="Velocity-resolved lags: RMS profile with bin edges, lags for equal-width and equal-flux bins" width="600">


### Step 8: `make_brains_input.py`: the BRAINS run folder
This script collects everything a BRAINS run needs into one folder per BLR model, ready to upload to the cluster. Choose:
- the **BLR models** you will run: type only those, e.g. `6`, or `4 5 6 7 8 9`, or `4-9`. One folder is made per model, with **FlagBLRModel** already set. The default is 6, the model used for the earlier runs.
- the **error method**: one per run; m0 was used for the earlier BRAINS runs
- the **continuum file**: the time-delay-checked one by default

The run templates come from `brains_resources/`, two folders above `software/`. This step replaces step 9 of Aidan's old README, which was done by hand.

```
python make_brains_input.py
python make_brains_input.py ../TON1187/ ../TON1187/brains/ ../TON1187/brains_input/ season2 -em m0 --models 4 5 6 7 8 9
```
Options: `--models <numbers>` (default 6), `--cont checked|unchecked|surveys`, `--resources <brains_resources folder>`, `--overwrite`.

Writes `brains_input/<season>/model<N>/` for each model, each one a complete run folder:
- `data/`: the continuum file and `brains_hb_<season>.txt_m#`
- `param_line2d`: the template, with **FlagBLRModel**, **Redshift** (from `parameters`), **ContinuumFile** and **Line2DFile** filled in
- `param/OPTIONS2D`, `param/OPTIONSCON`, `brains_start`, `post_process_start`: copied unchanged
- `parameters`: the object's parameters file

If a `model<N>/` folder already exists, the script stops so it doesn't overwrite your edits or BRAINS results. Tick "Replace an existing folder", or add `--overwrite`, to rebuild it, or leave that model out of the list. Upload each model folder and run BRAINS inside it.

**Still yours to set before running BRAINS:**
- anything in `param/OPTIONS2D` and `OPTIONSCON`
- nothing in the job scripts, normally. Each runs in the folder you submit it from, and the job names are already `brains-<season>-model<N>` and `brains-post-<season>-model<N>`. If your run differs, check the **settings** block at the top of `brains_start` / `post_process_start`: the BRAINS program, `CDNEST_LIB` (the CDNest library folder, default `~/CDNest_debug`), and the temperature (`-pt20` for post-processing). Memory, cores and time are the `#SBATCH` lines.

**Running on ARCC** (MedicineBow), for each model folder:
```
cd <your path>/season2/model6
sbatch brains_start            # the BRAINS run (up to 5.5 days)
sbatch post_process_start      # the posterior sample; can run while brains_start is still going
```
Then copy the result files back (see step 9).

### Step 9: `after_brains/analyze_brains.py`: after BRAINS — the mass, the lag, and is it any good?
Run this after BRAINS has finished and you have copied its `data/` results back into the run folder
(`brains_input/<season>/model<N>/`). It analyses one BLR model at a time: choose the model in the window. It puts the BRAINS results next to the CCF results from step 7 and checks them.

**What it works out**

| | BRAINS | CCF (from step 7) |
|---|---|---|
| H-beta lag (rest frame) | mean lag: centroid of the transfer function | CCF centroid ÷ (1 + z) |
| Black-hole mass | exp(ln Mbh) × 10⁶ M☉ | f × c τ V² / G with the RMS line width: σ_line (f = 4.47) **and** FWHM (f = 1.12), Woo et al. 2015 |
| Also | R_BLR, inclination, opening angle, lag vs velocity | RMS σ_line and FWHM (instrumental 925 km/s removed), lag vs velocity |

Plus the **implied f** = M_BRAINS / (c τ V² / G): the virial factor BRAINS says this AGN has.
BRAINS works in the rest frame (it divides the times by 1 + z), so the CCF lags are converted to match.
The line widths come from the RMS of the same nightly H-beta profiles BRAINS fit.

**The checks.** Each check is marked GOOD, CHECK or BAD. Click one in the window to see what it means and what to do about it:
- enough posterior samples; the temperature; how well the model fits the data (χ² per pixel)
- the mass, or other BLR parameters, piled up against the edge of their prior
- the CCF: peak r, how many σ the lag is from zero, whether the lag hits the end of the search range
- BRAINS lag vs CCF lag, and the implied f vs the usual f

```
python after_brains/analyze_brains.py
python after_brains/analyze_brains.py ../TON1187/brains_input/season2/model6 ../TON1187/after_brains/season2/model6 --ccf ../TON1187/ccf/season2 -em m0 --season season2
```
Options: `--lsf <km/s>` (default 925), `--nboot <n>` (line-width bootstraps, default 500), `--no-yanrong`, `--no-window`.

It needs Yan-Rong's **bbackend** package for his plots (`pip install` it from the zip in `brains_resources/`). Without it, everything else still works.

It works for any BLR model (1–9) and for both the BRAINS version on ARCC and newer ones (they name the mass and inclination parameters differently). Models 3 and 4 have no mean radius, only an inner radius (R_in).

Copy back only what the script needs (the `restart*` files are big and not used):
`data/` → `posterior_sample_2d.txt`, `posterior_sample_info_2d.txt`, `para_names_2d.txt`, `tran2d_rec.txt`, `pline2d_data.txt`, `con_rec.txt`, `line2d_rec.txt`, `clouds.txt`, `levels_2d.txt`, `sample_2d.txt`, `sample_info_2d.txt`.

Writes `after_brains/<season>/model<N>/`:
- `after_brains_<season>_model<N>_m#.txt`: the report, with every number and every check explained
- `after_brains_<season>_model<N>_m#_<plot>.png`: the window's plots (lag, mass, lag vs velocity, fit, line widths, parameters)
- `yanrong_plots/`: Yan-Rong's own plots, from his code unchanged: `results_2d.pdf`, `tran2d.pdf`, `tran1d.pdf`, `cdnest.pdf`, `fig_clouds.jpg`, `fig_clouds_los.jpg`, and `hist.png` (his corner plot)

**Memory.** Yan-Rong's code reads every BRAINS result file whole, which needed 2.8 GB for a 1902-sample run and crashed WSL. So:
- his plots are made from a temporary copy of the run thinned to 300 posterior samples (the most probable one is always kept);
- `cdnest.pdf` and the corner plot use **all** the samples;
- his corner plot is saved as PNG, because his PDF version alone needs more than 2.5 GB;
- each of his plotting processes is stopped if it asks for more than 2.5 GB.

The whole script stays under about 0.5 GB. All of this script's own numbers use every sample.

---

## 4. Full run, copy and paste

These commands are for TON1187, season 2. With the setup windows, just run each script with no arguments, in this order.

```
cd example_brains/software
python sub_nar.py
python grab_data.py
python run_pycali.py
python create_cont_dynmod.py
python brains_and_int_hb.py
python plot_cont_hb_fluxes.py
python ccf_lags.py
python make_brains_input.py
# ... BRAINS on the cluster, then copy data/ back into brains_input/season2/model<N>/ ...
python after_brains/analyze_brains.py
```

When it's done, `TON1187/brains_input/season2/model<N>/` holds one BRAINS run folder per model you listed. Each contains the continuum file, the H-beta line file, `param_line2d` with the BLR model, redshift and file names filled in, and the cluster job scripts. Upload the folders and run BRAINS in each.

---

## 5. What's in this folder

The 8 scripts you run (steps 1–8) are in `software/` itself. Everything else is in a subfolder:

| Folder / file | What it is |
|---|---|
| `backend_code/` | helpers the steps import. You don't run these. |
| `backend_code/setup_window.py` | the setup window every step opens |
| `backend_code/brains_tools.py` | small shared helpers for reading files and asking questions |
| `backend_code/ztf_sky_picker.py` | the ZTF sky picker. Used by `grab_data.py`; can also be run on its own. |
| `backend_code/PYCCF.py` | pyCCF by Sun & Grier, unchanged |
| `backend_code/measure_linewidth.py` | FWHM and σ_line with a pixel bootstrap (Peterson et al. 2004 / MAHA), from `research/software/`; only `np.trapz` updated for numpy 2. Used by step 9. |
| `after_brains/analyze_brains.py` | step 9: BRAINS results vs CCF, with checks |
| `old_code/` | the original scripts from before the rewrite, plus Aidan's scripts the pipeline doesn't use (below) |
| `old_code/check_model_params.py`, `correlation_test.py`, `view_mass_dist.py` | Aidan's: for analysing BRAINS results **after** a BRAINS run (replaced by step 9) |
| `old_code/mfv_cont_adj.py` | Aidan's mean-fractional-variance continuum adjustment (old step 7b). **Not updated** for the new folder layout. |
| `old_code/com_list.py` | Aidan's: makes `combined.txt_<season>` (list of nights). Optional: `brains_and_int_hb.py` uses that file if it exists, otherwise `flux.lst_<season>`. |
| `old_code/plot_meanrms.py` | Aidan's mean/RMS spectrum plot |
| `readme_images/` | the pictures in this README |
| `dev_testing/` | scratch files from testing; not needed to run anything |
| `software_notes.txt` | Aidan's original notes on the scripts. They describe the old versions. |
