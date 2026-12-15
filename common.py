"""Shared helpers: loading processed arrays, band selection, metrics, GeoTIFF output."""
import json
import numpy as np

from config import PROC, GROUPS


def load_meta():
    with open(PROC / "meta.json") as f:
        return json.load(f)


def band_names(meta):
    return meta["static_bands"] + meta["dyn_bands"]


def select_channels(meta, drop_groups=()):
    """Indices into [static | dyn] channels after dropping ablation groups."""
    names = band_names(meta)
    drop = {b for g in drop_groups for b in GROUPS[g]}
    idx = [i for i, n in enumerate(names) if n not in drop]
    return idx, [names[i] for i in idx]


def open_year(y):
    st = np.load(PROC / "static.npy", mmap_mode="r")
    dy = np.load(PROC / f"dyn_{y}.npy", mmap_mode="r")
    lb = np.load(PROC / f"label_{y}.npy", mmap_mode="r")
    return st, dy, lb


def load_split():
    return np.load(PROC / "split.npy")


# ---------------------------------------------------------------- metrics
def metrics(y, p, thr=None):
    """y in {0,1}, p in [0,1]. If thr is None the F1-optimal threshold is used (do that on val only)."""
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
    y = np.asarray(y).astype(np.uint8)
    p = np.asarray(p, dtype=np.float32)
    out = {"n": int(y.size), "pos_frac": float(y.mean()),
           "auc_roc": float(roc_auc_score(y, p)), "auc_pr": float(average_precision_score(y, p))}
    if thr is None:
        pr, rc, th = precision_recall_curve(y, p)
        f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
        thr = float(th[np.argmax(f1[:-1])])
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    out.update({"thr": float(thr),
                "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                "f1": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
                "area_error_pct": 100 * (pred.sum() - y.sum()) / max(y.sum(), 1)})
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[order]) / max(y.sum(), 1)
    for k in (5, 10, 20, 30):
        out[f"capture_top{k}"] = float(cum[int(len(cum) * k / 100) - 1])
    return out


def fmt(m):
    return (f"AUC {m['auc_roc']:.3f}  AP {m['auc_pr']:.3f}  F1 {m['f1']:.3f}  IoU {m['iou']:.3f}  "
            f"P {m['precision']:.2f} R {m['recall']:.2f}  areaErr {m['area_error_pct']:+.0f}%  "
            f"top10%->{m['capture_top10']:.2f} top20%->{m['capture_top20']:.2f}  (pos {m['pos_frac']:.3f}, n {m['n']:,})")


# ---------------------------------------------------------------- output
def save_geotiff(path, arr, meta, nodata=None, dtype="float32"):
    import rasterio
    from rasterio.transform import Affine
    g = meta["geo"]
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.open(path, "w", driver="GTiff", height=g["height"], width=g["width"], count=arr.shape[0],
                       dtype=dtype, crs=g["crs"], transform=Affine(*g["transform"]), nodata=nodata,
                       compress="deflate", tiled=True) as d:
        d.write(arr.astype(dtype))


def susceptibility_classes(prob, valid):
    """5 classes (1 very low .. 5 very high) by quantile breaks of predicted probability over valid pixels."""
    q = np.quantile(prob[valid], [0.5, 0.7, 0.85, 0.95])
    cls = np.digitize(prob, q).astype(np.uint8) + 1
    cls[~valid] = 0
    return cls, q
