# Assam flood-susceptibility model (CNN + GCN + Transformer)

The model takes a **pre-flood** Sentinel-1 / Sentinel-2 stack plus static terrain and hydrology layers. It outputs a per-pixel flood probability and 5 susceptibility classes. It never sees the flood-time image: flood-season SAR is used only to make the labels.

The study area is 92.0–93.5°E, 25.8–26.8°N (Nagaon, Morigaon, Hojai and the Brahmaputra reach), on a 30 m grid in EPSG:32646 (5013 × 3705 px).

## Data (`data/raw/`, exported from GEE)

| File | Bands |
|---|---|
| `s1_baseline_<yr>.tif` | Pre-flood VV, VH (dB). **Model input.** |
| `s1_floodmin_<yr>.tif`, `s1_2022-06-16/28.tif` | Flood-season VV, VH. Used **for labels and QC only.** |
| `s2_premonsoon_ndvi_<yr>.tif` | NDVI, MNDWI |
| `terrain_hydro_30m.tif` | elevation, slope, HAND, log10(1+upstream area), river width, distance to river, TWI |
| `jrc_water_30m.tif` | JRC occurrence, seasonality |
| `esa_worldcover_2021.tif` | WorldCover classes, one-hot encoded |
| `chirps_monsoon_<yr>.tif` | Monsoon rainfall. **Not used as input:** it is only known after the season. |
| `flood_labels_multiyear.tif` | flood_<yr> for 2017, 2019, 2020, 2022, 2024, plus frequency and n_years |

Years: 2017, 2019, 2020, 2022, 2024. Training uses 2017–2022. **2024 is held out as the "future" test year.**

**New here? Start with [PLAN.md](PLAN.md)**: it covers the goal, status, task list and evaluation rules.

| Path | Contents |
|---|---|
| [PLAN.md](PLAN.md) | Project plan and hand-off: what's done, what to run next |
| [colab_run.ipynb](colab_run.ipynb) | Runs everything on Google Colab |
| [results/RUNS.md](results/RUNS.md) | Experiment log: add a row per run |
| [gee/](gee/) | Google Earth Engine export scripts (to be added) |
| [docs/references.md](docs/references.md) | Papers this work builds on |

## Pipeline

The data is **not** in git: it's about 2.6 GB of GeoTIFFs in shared Google Drive folders, and `download_data.py` fetches it.

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/Colab: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA; skip on Colab
pip install -r requirements.txt

python download_data.py             # GEE exports -> data/raw (~2.6 GB)
python prepare_data.py              # normalised stacks, cleaned labels, spatial split -> data/processed
python baseline_gbm.py              # LightGBM + Random Forest per-pixel baselines
python train.py --model unet --name unet
python train.py --model hybrid --name hybrid
python predict.py --ckpt outputs/hybrid/best.pt --year 2024
```

### Ablations (for the paper)

```bash
python train.py --model hybrid --edges plain     --name hybrid_plain_edges   # hydrological vs plain graph edges
python train.py --model hybrid --no-gcn          --name cnn_transformer
python train.py --model hybrid --no-transformer  --name cnn_gcn
python train.py --model hybrid --drop jrc        --name hybrid_no_jrc        # also: s1 s2 terrain hydro landcover
python baseline_gbm.py --drop jrc
```

## Design decisions

**Label cleaning** happens on top of the GEE labels. A pixel is ignored (not used for training or scoring) when:
- its S1 value is below -35 dB (border noise; this removed 35–308 km² of false floods per year);
- it is permanent water (JRC occurrence ≥ 50).

Hills (HAND > 20 m or slope > 5°) were already left unlabelled by the GEE export.

**Split:**
- The map is divided into 512 px blocks (15 km). The blocks are stratified by flood fraction and assigned 3:1:1 to train, val and test.
- Training uses train blocks from 2017–2022. The threshold and best epoch are chosen on val blocks.
- The headline metric is **test blocks × 2024**: unseen area and unseen year.

**Hybrid model** (`models.py`):

| Part | What it does |
|---|---|
| CNN | U-Net encoder, 5 levels. |
| GCN | SLIC superpixels at 1/4 resolution (about 160 per 256 px tile) are the graph nodes. Each edge is gated by an MLP on hydrological attributes: elevation drop, HAND drop, shared river channel and contact length. Node outputs are scattered back to pixels and fused into the 1/4 skip connection. |
| Transformer | 2-layer encoder over the 1/16 bottleneck tokens. |
| Decoder | U-Net decoder. |
| Loss | 10 · focal (α = 0.6, γ = 2) + Dice, with ignore pixels excluded. |

**Metrics:** AUC-ROC, AUC-PR, and F1 / IoU / precision / recall / area error at the val-chosen threshold. Capture curve: the share of flooded pixels that fall in the top 5/10/20/30% of predicted risk.

## Known label limitations (from QC)

1. **Paddy.** About 5% of pixels are flooded in all 5 years, and 91% of those are cropland. Some are likely monsoon paddy rather than floods.
2. **Composite bias.** The `floodmin` minimum composite inflates flood area compared with single dates (2022: 1,532 km² vs 1,269 / 1,435 km²). A per-pixel count of water dates (`n_water_dates`) from GEE would fix this.
3. **No external validation yet.** Labels still need checking against NRSC Bhuvan / NDEM flood maps.

## Hardware

A local RTX 2050 (4 GB) runs U-Net and the hybrid at `--batch 8 --base 32` with AMP. For larger tiles or `--base 64`, use Colab: copy `flood_model/` with `data/processed/` and run the same commands.
