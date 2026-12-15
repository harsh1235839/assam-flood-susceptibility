# Project plan: flood-susceptibility mapping for Assam with CNN + GCN + Transformer

**Audience:** the collaborator who will run training and experiments. Read this first, then [README.md](README.md) for the commands.

## 1. Goal

Train a model that takes a **pre-flood** satellite image of an area and highlights **where floods are likely**. Inputs are:
- pre-monsoon Sentinel-1 radar and Sentinel-2 indices;
- terrain and hydrology layers.

Labels come from Sentinel-1 change detection during past floods. The flood-time image is only used to make labels; it is never a model input.

The research claim is that a hybrid **CNN + graph network on hydrologically connected superpixels + Transformer** beats:
- per-pixel machine learning (LightGBM, Random Forest);
- a plain CNN (U-Net).

It should also generalise to **a year it never saw (2024)**.

This improves on the EarthSense AI paper (Gandhi and Rana). That paper used a single 2022 event, proxy labels and a 226 m grid; its best F1 was 0.131.

| | EarthSense paper | This project |
|---|---|---|
| Flood events | 1 (2022) | 5 (2017, 2019, 2020, 2022, 2024) |
| Resolution | 226 m | 30 m |
| Labels | Proxy | S1 change detection, cleaned, to be checked against NRSC maps |
| Test | Random cells, same event | Unseen year **and** unseen area |
| Graph | Grid cells | Superpixels with hydrology-aware edges |

## 2. Study area and data

**Area:**
- 92.0–93.5°E, 25.8–26.8°N (Nagaon, Morigaon, Hojai and the Brahmaputra reach).
- About 16,700 km², of which about 8,300 km² is labelled floodplain.
- Grid: 30 m, EPSG:32646, 5013 × 3705 px.
- The east edge (about 20%) is outside the Sentinel-1 track 41 footprint, so it has no labels.

**Data:** exported from Google Earth Engine to Google Drive (about 2.6 GB). `python download_data.py` fetches it. The files are listed in [README.md](README.md#data-dataraw-exported-from-gee).

**Model inputs** (23 channels, built by `prepare_data.py`):

| Group | Channels |
|---|---|
| s1 (year-specific, pre-flood) | VV, VH, VV−VH, s1_valid flag |
| s2 (year-specific, pre-monsoon) | NDVI, MNDWI |
| terrain | elevation, slope, log HAND, TWI |
| hydro | log upstream area, log river width, log distance to river |
| jrc | JRC occurrence, seasonality |
| landcover | ESA WorldCover 2021 one-hot (8 classes) |

CHIRPS monsoon rainfall is deliberately **not** an input. It is only known after the season, so using it would leak future information.

**Labels** come from `flood_labels_multiyear.tif`, after cleaning in `prepare_data.py`:

| Year | Flooded | Flood fraction | False floods removed by cleaning |
|---|---|---|---|
| 2017 | 1,783 km² | 21.4% | 159 km² |
| 2019 | 1,640 km² | 20.0% | 308 km² |
| 2020 | 2,015 km² | 24.1% | 55 km² |
| 2022 | 1,496 km² | 17.9% | 35 km² |
| 2024 | 1,520 km² | 18.4% | 211 km² |

Cleaning ignores pixels with S1 values below -35 dB (scene-border noise) and permanent water (JRC occurrence ≥ 50).

## 3. Evaluation protocol (fixed, don't change it between models)

- **Spatial split:** 512 px (15 km) blocks, stratified by flood fraction and split 3:1:1 into train, val and test. The split is fixed by seed 42 in `prepare_data.py`. The three splits have similar flood fractions (about 0.14–0.25 by year).
- **Fit** on train blocks of 2017, 2019, 2020 and 2022.
- **Model selection** (best epoch and decision threshold) on val blocks of the same years.
- **Headline result: test blocks of 2024** (unseen area and unseen year). Also report all of 2024 and the test blocks of the training years.
- **Metrics:**
  - AUC-ROC and AUC-PR;
  - F1, IoU, precision, recall and area error, at the threshold chosen on val;
  - capture curve: the share of flooded pixels that fall in the top 5/10/20/30% of predicted risk.
- **Map output:** probability GeoTIFF plus 5 susceptibility classes (quantile breaks at 50/70/85/95%).

## 4. Status (as of 16 Dec 2026)

| Item | Status |
|---|---|
| GEE exports (S1, S2, terrain, hydrology, JRC, WorldCover, CHIRPS, labels) | Done |
| Data QC and label cleaning, spatial split (`prepare_data.py`) | Done and tested |
| Baselines (`baseline_gbm.py`) | Written; first run was interrupted, so **no numbers yet** |
| U-Net, hybrid model, training, prediction (`models.py`, `dataset.py`, `train.py`, `predict.py`) | Smoke-tested on an RTX 2050 (4 GB): 5 steps each of hybrid, U-Net and an ablation, plus `predict.py`. All run end to end, about 9 s per 5 steps at batch 8. **No real training yet.** |
| Cleaner labels (`n_water_dates`) | Not started, needs a GEE change (task 6) |
| Validation against NRSC Bhuvan / NDEM maps | Not started (task 7) |

## 5. Tasks, in order

### Phase A: get it running (day 1–2)
1. **Set up and smoke test.**
   - `pip install -r requirements.txt`, then `python download_data.py`, then `python prepare_data.py`.
   - Then run: `python train.py --model hybrid --epochs 1 --steps 5 --val-tiles 10 --workers 0 --name smoke`.
   - Fix anything that breaks. Report GPU memory use and seconds per epoch.
2. **Baselines.** Run `python baseline_gbm.py` and record its scores and feature importance. Every other model is compared against this.

### Phase B: main results (week 1)
3. **U-Net:** `python train.py --model unet --name unet`
4. **Hybrid (full model):** `python train.py --model hybrid --name hybrid`
   - On a 4 GB GPU use `--batch 8 --base 32`. On Colab or a larger GPU, try `--batch 16` or `--base 48`.
   - If val AUC-PR is still climbing at epoch 30, increase `--epochs`.

### Phase C: ablations (week 2), which are the evidence for the paper
5. Run each of these with the same settings as task 4:

| Ablation | Command flags | Question it answers |
|---|---|---|
| Hydro edges vs plain edges | `--edges plain` | Does hydrology-aware graph design help? (**main claim**) |
| No GCN | `--no-gcn` | What does the graph add? |
| No Transformer | `--no-transformer` | What does global context add? |
| Leave one group out | `--drop s1` / `s2` / `terrain` / `hydro` / `jrc` / `landcover` | Which inputs matter? |

The EarthSense paper admitted it never ran the leave-one-group-out test, so this fills a known gap. **Check the JRC ablation especially:** JRC history includes 2017–2020 floods seen by Landsat, so it may make results look better than they are.

### Phase D: better labels and validation (in parallel, owner: the data owner)
6. **GEE label fix.** For each year, export `n_water_dates` and `n_dates`: the number of flood-season Sentinel-1 dates on which each pixel was water, and the total number of dates.
   - Then flood = water on 2 or more dates. This removes two known problems:
     - the minimum-composite bias: the 2022 label is 1,532 km² vs 1,269 / 1,435 km² on the single dates;
     - part of the paddy false floods: about 5% of pixels are flooded in all 5 years, and 91% of those are cropland.
   - After this, rerun `prepare_data.py` and tasks 2–4.
7. **External validation.** Download NRSC Bhuvan / NDEM flood inundation maps for June 2022 (and 2024 if available). Report the agreement of (a) our labels and (b) model predictions with them. This is the check reviewers will ask for.

### Phase E: robustness (week 3)
8. **Leave one year out.** Train on three of 2017, 2019, 2020 and 2022, test on the fourth, and do this for every year. Report mean ± std.
9. **Optional, if time allows:**
   - Mamba in place of the Transformer (cheaper on long sequences). See the CFAS-Mamba, DAMamba, HyPyraMamba and WSSMamba references.
   - Wavelet low/high-frequency features to sharpen flood boundaries.
   - DAMamba-style domain adaptation to transfer to another district (for example Cachar).

### Phase F: deliverables (week 3–4)
10. Results table covering all models and ablations, with every metric in section 3 for the 2024 test.
11. Maps:
    - the 2024 probability and 5-class susceptibility GeoTIFFs;
    - a figure comparing them with the actual 2024 flood;
    - a capture-curve figure.
12. Paper draft: data, labels and QC, method, results, ablations, and limitations (section 7).

## 6. Hand-off rules

- **Don't change the split, seed or test year** without telling everyone, or results won't be comparable.
- Each experiment writes to `outputs/<name>/`, which holds `results.json`, `best.pt` and GeoTIFFs. Commit only `results.json` (copy it into `results/<name>.json`). Checkpoints and rasters stay out of git.
- Record every run in `results/RUNS.md`: name, command, date, headline AUC-PR / F1 / IoU, and notes.
- The data lives in Drive, not git. If GEE exports change, update `download_data.py` and note it here.

## 7. Known limitations to report

1. Labels come from SAR change detection, which misses water under vegetation and in built-up areas.
2. Paddy fields and seasonal wetlands may appear as floods (task 6 reduces this).
3. The east edge of the study area has no Sentinel-1 coverage, so it has no labels.
4. A pre-flood image cannot know the coming season's rainfall. The model predicts **susceptibility** (where water goes when it floods), not the outline of a specific future flood.
5. Only one region has been tested. Transfer to other districts is still untested.

## 8. Timeline

| Week | Work |
|---|---|
| 1 | Phase A + B: baselines, U-Net, hybrid. Phase D started in parallel. |
| 2 | Phase C ablations; retrain on cleaned labels if task 6 is done. |
| 3 | Phase E robustness, validation against NRSC. |
| 4 | Phase F figures, tables, draft. |
