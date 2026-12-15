"""Step 1: build model-ready arrays from the GEE exports.

Outputs in data/processed/:
  static.npy          (C_s, H, W) float16, normalised; NaN -> 0
  dyn_<year>.npy      (C_d, H, W) float16, normalised pre-flood S1 + S2 for that year, last band = s1_valid
  label_<year>.npy    (H, W) int8: 1 flood, 0 not flooded, -1 ignore
  label_freq.npy      (H, W) int8: years flooded (0-5), -1 ignore
  split.npy           (H, W) uint8: 0 train, 1 val, 2 test, 255 no labels
  meta.json           band names, normalisation stats, georeferencing

Label cleaning (on top of the GEE labels):
  - ignore pixels where the pre-flood or flood-season S1 is missing or < ARTIFACT_DB (border noise)
  - ignore permanent water (JRC occurrence >= PERM_WATER_OCC) so rivers are not taught as "safe"
"""
import json
import numpy as np
import rasterio

from config import (RAW, PROC, YEARS, TRAIN_YEARS, LABEL_FILE, ARTIFACT_DB,
                    PERM_WATER_OCC, WORLDCOVER, BLOCK, SPLIT_PATTERN, SEED)


def read(name):
    with rasterio.open(RAW / name) as d:
        return d.read().astype("float32"), list(d.descriptions)


def s1_ok(arr):
    vv, vh = arr[0], arr[1]
    return np.isfinite(vv) & np.isfinite(vh) & (vv > ARTIFACT_DB) & (vh > ARTIFACT_DB)


def stats(a, mask=None, n=2_000_000, seed=0):
    v = a[mask] if mask is not None else a.ravel()
    v = v[np.isfinite(v)]
    if v.size > n:
        v = np.random.default_rng(seed).choice(v, n, replace=False)
    return float(v.mean()), float(v.std() + 1e-6)


def norm16(a, m, s):
    out = (a - m) / s
    out[~np.isfinite(out)] = 0
    return out.astype("float16")


def make_split(lab_years, H, W):
    """Assign BLOCK x BLOCK blocks to train/val/test, stratified by flood fraction."""
    nby, nbx = -(-H // BLOCK), -(-W // BLOCK)
    lab = np.stack(lab_years)
    blocks = []
    for by in range(nby):
        for bx in range(nbx):
            sl = (slice(None), slice(by * BLOCK, (by + 1) * BLOCK), slice(bx * BLOCK, (bx + 1) * BLOCK))
            b = lab[sl]
            n_lab = (b >= 0).sum()
            if n_lab < 0.05 * b[0].size * len(lab_years):
                continue
            blocks.append((by, bx, (b == 1).sum() / n_lab))
    rng = np.random.default_rng(SEED)
    blocks.sort(key=lambda t: t[2])
    split = np.full((H, W), 255, np.uint8)
    for i in range(0, len(blocks), len(SPLIT_PATTERN)):
        grp = blocks[i:i + len(SPLIT_PATTERN)]
        pat = rng.permutation(SPLIT_PATTERN)[:len(grp)]
        for (by, bx, _), s in zip(grp, pat):
            split[by * BLOCK:(by + 1) * BLOCK, bx * BLOCK:(bx + 1) * BLOCK] = s
    return split


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    with rasterio.open(RAW / "terrain_hydro_30m.tif") as d:
        terr = d.read().astype("float32")
        t = dict(zip(d.descriptions, terr))
        geo = {"crs": d.crs.to_wkt(), "transform": list(d.transform)[:6], "height": d.height, "width": d.width}
    H, W = geo["height"], geo["width"]
    print(f"grid {W} x {H}")

    jrc, _ = read("jrc_water_30m.tif")
    occ, seas = jrc[0], jrc[1]
    wc = read("esa_worldcover_2021.tif")[0][0]

    # ---- static bands
    cont = [
        ("elevation", t["elevation"]),
        ("slope", t["slope"]),
        ("hand_log", np.log1p(np.clip(t["hand"], 0, None))),
        ("log10_upa", t["log10_upa_km2"]),
        ("river_width_log", np.log1p(np.clip(t["river_width"], 0, None))),
        ("dist_river_log", np.log1p(np.clip(t["dist_river_m"], 0, None))),
        ("twi", t["twi"]),
        ("jrc_occurrence", occ),
        ("jrc_seasonality", seas),
    ]
    meta = {"geo": geo, "static_bands": [], "dyn_bands": [], "stats": {}}
    static = []
    for name, a in cont:
        m, s = stats(a)
        meta["stats"][name] = [m, s]
        meta["static_bands"].append(name)
        static.append(norm16(a, m, s))
    for c in WORLDCOVER:
        meta["static_bands"].append(f"wc_{c}")
        static.append((wc == c).astype("float16"))
    np.save(PROC / "static.npy", np.stack(static))
    del static, terr, t
    print("static:", meta["static_bands"])

    # ---- dynamic (pre-flood) bands per year; stats pooled over training years only
    dyn_names = ["VV", "VH", "VV_minus_VH", "ndvi", "mndwi"]
    raw_dyn, ok_dyn = {}, {}
    for y in YEARS:
        s1, _ = read(f"s1_baseline_{y}.tif")
        s2, _ = read(f"s2_premonsoon_ndvi_{y}.tif")
        ok = s1_ok(s1)
        vv = np.where(ok, s1[0], np.nan)
        vh = np.where(ok, s1[1], np.nan)
        raw_dyn[y] = [vv, vh, vv - vh, s2[0], s2[1]]
        ok_dyn[y] = ok
    for i, name in enumerate(dyn_names):
        pooled = np.concatenate([raw_dyn[y][i][::7, ::7].ravel() for y in TRAIN_YEARS])
        meta["stats"][name] = list(stats(pooled))
    meta["dyn_bands"] = dyn_names + ["s1_valid"]
    for y in YEARS:
        bands = [norm16(raw_dyn[y][i], *meta["stats"][n]) for i, n in enumerate(dyn_names)]
        bands.append(ok_dyn[y].astype("float16"))
        np.save(PROC / f"dyn_{y}.npy", np.stack(bands))
    print("dyn:", meta["dyn_bands"])

    # ---- labels
    lab, lnames = read(LABEL_FILE)
    perm = occ >= PERM_WATER_OCC
    labels = {}
    report = {}
    for i, y in enumerate(YEARS):
        fm, _ = read(f"s1_floodmin_{y}.tif")
        l = lab[i]
        ign = ~np.isfinite(l) | ~ok_dyn[y] | ~s1_ok(fm) | perm
        out = np.where(ign, -1, l > 0.5).astype("int8")
        removed = (np.isfinite(l) & (l > 0.5) & ign).sum()
        labels[y] = out
        np.save(PROC / f"label_{y}.npy", out)
        n = (out >= 0).sum()
        report[y] = {"labelled_px": int(n), "flood_px": int((out == 1).sum()),
                     "flood_frac": float((out == 1).sum() / max(n, 1)),
                     "flood_km2": float((out == 1).sum() * 900 / 1e6),
                     "flood_px_removed_by_cleaning_km2": float(removed * 900 / 1e6)}
        print(y, report[y])
    freq = lab[6]
    any_ign = np.stack([labels[y] < 0 for y in YEARS]).any(0)
    np.save(PROC / "label_freq.npy", np.where(~np.isfinite(freq) | any_ign, -1, freq).astype("int8"))

    # ---- spatial split
    split = make_split([labels[y] for y in TRAIN_YEARS], H, W)
    np.save(PROC / "split.npy", split)
    for s, nm in [(0, "train"), (1, "val"), (2, "test")]:
        m = split == s
        fr = [float((labels[y][m] == 1).sum() / max((labels[y][m] >= 0).sum(), 1)) for y in YEARS]
        report[f"split_{nm}"] = {"km2": float(m.sum() * 900 / 1e6), "flood_frac_by_year": dict(zip(map(str, YEARS), fr))}
        print(nm, report[f"split_{nm}"])
    meta["label_report"] = report
    with open(PROC / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print("done ->", PROC)


if __name__ == "__main__":
    main()
