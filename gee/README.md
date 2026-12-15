# Google Earth Engine scripts

**TODO (data owner):** add the GEE scripts that produced the exports in Google Drive.

They were:
- `s1_baseline_*` and `s1_floodmin_*`
- `s2_premonsoon_ndvi_*`
- `terrain_hydro_30m`
- `jrc_water_30m`
- `esa_worldcover_2021`
- `chirps_monsoon_*`
- `flood_labels_multiyear`

For each script, record:
- the date windows used for the baseline and flood season each year;
- the S1 orbit filter (relative orbit 41, ascending);
- the speckle filter;
- the label thresholds.

Planned addition (PLAN.md, task 6): per-year `n_water_dates` and `n_dates` bands.

GEE datasets used:

| Dataset | GEE ID |
|---|---|
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` |
| Copernicus DEM | `COPERNICUS/DEM/GLO30` |
| MERIT Hydro | `MERIT/Hydro/v1_0_1` |
| JRC Global Surface Water | `JRC/GSW1_4/GlobalSurfaceWater` |
| ESA WorldCover | `ESA/WorldCover/v200` |
| Sentinel-2 SR | `COPERNICUS/S2_SR_HARMONIZED` |
| CHIRPS | `UCSB-CHG/CHIRPS/DAILY` |
