"""Step 2: per-pixel baselines (LightGBM and Random Forest).

Train: train blocks of TRAIN_YEARS. Threshold: chosen on val blocks of TRAIN_YEARS.
Test:  (a) test blocks of 2024 (unseen year + unseen area)   <- headline number
       (b) all labelled pixels of 2024 (unseen year)
       (c) test blocks of the training years (unseen area only)

    python baseline_gbm.py                     # LightGBM + RF, all bands
    python baseline_gbm.py --drop jrc s1       # ablation
"""
import argparse, json, time
import numpy as np

from config import OUT, TRAIN_YEARS, TEST_YEAR, SEED
from common import load_meta, select_channels, open_year, load_split, metrics, fmt, save_geotiff, susceptibility_classes


def pixels(years, split, which, ch, n_per_year=None, balanced=False, rng=None):
    X, Y = [], []
    for y in years:
        st, dy, lb = open_year(y)
        lab = np.asarray(lb)
        m = (lab >= 0) & (split == which) if which is not None else (lab >= 0)
        idx = np.flatnonzero(m)
        if n_per_year and idx.size > n_per_year:
            if balanced:
                pos, neg = idx[lab.ravel()[idx] == 1], idx[lab.ravel()[idx] == 0]
                h = n_per_year // 2
                idx = np.concatenate([rng.choice(pos, min(h, pos.size), replace=False),
                                      rng.choice(neg, min(n_per_year - min(h, pos.size), neg.size), replace=False)])
            else:
                idx = rng.choice(idx, n_per_year, replace=False)
        idx.sort()
        full = np.concatenate([st.reshape(st.shape[0], -1)[:, idx], dy.reshape(dy.shape[0], -1)[:, idx]]).astype(np.float32)
        X.append(full[ch].T)
        Y.append(lab.ravel()[idx])
    return np.concatenate(X), np.concatenate(Y)


def predict_map(model, y, ch, chunk=2_000_000):
    st, dy, lb = open_year(y)
    H, W = lb.shape
    out = np.zeros(H * W, np.float32)
    s2, d2 = st.reshape(st.shape[0], -1), dy.reshape(dy.shape[0], -1)
    for a in range(0, H * W, chunk):
        X = np.concatenate([s2[:, a:a + chunk], d2[:, a:a + chunk]]).astype(np.float32)[ch].T
        out[a:a + chunk] = model.predict_proba(X)[:, 1]
    return out.reshape(H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", nargs="*", default=[], help="band groups to drop (see config.GROUPS)")
    ap.add_argument("--n-train", type=int, default=250_000, help="training pixels per year (class-balanced)")
    ap.add_argument("--models", nargs="*", default=["lgbm", "rf"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    meta = load_meta()
    ch, names = select_channels(meta, a.drop)
    split = load_split()
    tag = a.name or ("gbm" + ("_no_" + "_".join(a.drop) if a.drop else ""))
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(names)} bands: {names}")

    Xtr, ytr = pixels(TRAIN_YEARS, split, 0, ch, a.n_train, balanced=True, rng=rng)
    Xva, yva = pixels(TRAIN_YEARS, split, 1, ch, 300_000, rng=rng)
    print(f"train {Xtr.shape} pos {ytr.mean():.2f} | val {Xva.shape} pos {yva.mean():.3f}")

    results = {"bands": names}
    for mname in a.models:
        t0 = time.time()
        if mname == "lgbm":
            import lightgbm as lgb
            model = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8, min_child_samples=50,
                                       random_state=SEED, verbose=-1)
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
            imp = model.booster_.feature_importance("gain")
        else:
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                           n_jobs=-1, random_state=SEED)
            sub = rng.choice(len(ytr), min(len(ytr), 400_000), replace=False)
            model.fit(Xtr[sub], ytr[sub])
            imp = model.feature_importances_
        print(f"\n=== {mname}  (fit {time.time() - t0:.0f}s)")
        r = {"importance": dict(sorted(zip(names, map(float, imp / imp.sum())), key=lambda t: -t[1]))}
        r["val"] = metrics(yva, model.predict_proba(Xva)[:, 1])
        thr = r["val"]["thr"]
        print("val  (train yrs, val blocks)      ", fmt(r["val"]))

        p24 = predict_map(model, TEST_YEAR, ch)
        lab24 = np.load(open_year(TEST_YEAR)[2].filename)
        m = (lab24 >= 0) & (split == 2)
        r["test_2024_testblocks"] = metrics(lab24[m], p24[m], thr)
        m = lab24 >= 0
        r["test_2024_all"] = metrics(lab24[m], p24[m], thr)
        Xte, yte = pixels(TRAIN_YEARS, split, 2, ch, 300_000, rng=rng)
        r["test_trainyears_testblocks"] = metrics(yte, model.predict_proba(Xte)[:, 1], thr)
        print("TEST 2024, test blocks (headline)  ", fmt(r["test_2024_testblocks"]))
        print("test 2024, all blocks              ", fmt(r["test_2024_all"]))
        print("test train-years, test blocks      ", fmt(r["test_trainyears_testblocks"]))
        print("top features:", list(r["importance"].items())[:8])
        results[mname] = r

        valid = np.load(open_year(TEST_YEAR)[1].filename, mmap_mode="r")[-1] > 0.5
        save_geotiff(out_dir / f"{mname}_prob_{TEST_YEAR}.tif", np.where(valid, p24, np.nan), meta, nodata=np.nan)
        cls, q = susceptibility_classes(p24, valid)
        save_geotiff(out_dir / f"{mname}_classes_{TEST_YEAR}.tif", cls, meta, nodata=0, dtype="uint8")
        r["class_breaks"] = q.tolist()

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=1)
    print("\nsaved ->", out_dir)


if __name__ == "__main__":
    main()
