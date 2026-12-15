"""Shared settings for the Assam flood-susceptibility pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"            # GEE exports, as downloaded from Drive
PROC = ROOT / "data" / "processed"     # normalised stacks, labels, split map
OUT = ROOT / "outputs"                 # models, metrics, prediction GeoTIFFs

YEARS = [2017, 2019, 2020, 2022, 2024]
TRAIN_YEARS = [2017, 2019, 2020, 2022]   # labels used for fitting (train blocks) and model selection (val blocks)
TEST_YEAR = 2024                          # never seen in training: the "future flood" test

LABEL_FILE = "flood_labels_multiyear.tif"  # bands 1-5 = flood_<year>, 6 = frequency, 7 = n_years_flooded

ARTIFACT_DB = -35.0      # S1 values below this are border noise / no-data fill, not water
PERM_WATER_OCC = 50      # JRC occurrence >= this is permanent water: excluded from labels
WORLDCOVER = [10, 20, 30, 40, 50, 60, 80, 90]  # tree, shrub, grass, crop, built, bare, water, wetland

BLOCK = 512              # spatial split block size in pixels (15.4 km at 30 m)
SPLIT_PATTERN = [0, 0, 0, 1, 2]  # per 5 blocks of similar flood fraction: 3 train, 1 val, 1 test
SEED = 42

# Band groups that can be dropped for ablations (names must match meta["bands"]).
GROUPS = {
    "s1": ["VV", "VH", "VV_minus_VH"],
    "s2": ["ndvi", "mndwi"],
    "terrain": ["elevation", "slope", "hand_log", "twi"],
    "hydro": ["log10_upa", "river_width_log", "dist_river_log"],
    "jrc": ["jrc_occurrence", "jrc_seasonality"],
    "landcover": [f"wc_{c}" for c in WORLDCOVER],
}
