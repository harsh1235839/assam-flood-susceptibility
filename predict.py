"""Full-map sliding-window prediction with a trained CNN/hybrid checkpoint.

    python predict.py --ckpt outputs/hybrid/best.pt --year 2024
Writes <run>/prob_<year>.tif (flood probability) and classes_<year>.tif (5 susceptibility classes).
Give any year that has dyn_<year>.npy, i.e. a pre-flood S1 + S2 stack; no flood-time image is needed.
"""
import argparse, json
import numpy as np
import torch

from config import PROC
from common import load_meta, save_geotiff, susceptibility_classes
from dataset import build_graph, collate, graph_channel_index
from models import build_model


@torch.no_grad()
def predict_year(model, year, ch, cfg, device, tile=256, stride=192, batch=8):
    meta = load_meta()
    st = np.load(PROC / "static.npy", mmap_mode="r")
    dy = np.load(PROC / f"dyn_{year}.npy", mmap_mode="r")
    H, W = st.shape[1:]
    gidx = graph_channel_index(meta) if cfg["model"] != "unet" and cfg["use_gcn"] else None
    rows = list(range(0, H - tile, stride)) + [H - tile]
    cols = list(range(0, W - tile, stride)) + [W - tile]
    wy = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    wgt = np.minimum.outer(wy, wy) ** 0.5            # down-weight tile borders when blending
    acc = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)
    model.eval()
    jobs = [(r, c) for r in rows for c in cols]
    for k in range(0, len(jobs), batch):
        items = []
        for r, c in jobs[k:k + batch]:
            full = np.concatenate([st[:, r:r + tile, c:c + tile], dy[:, r:r + tile, c:c + tile]]).astype(np.float32)
            it = {"x": torch.from_numpy(full[ch]), "y": torch.zeros(tile, tile, dtype=torch.long), "meta": (year, r, c)}
            if gidx is not None:
                seg, ei, ea = build_graph(full, gidx, edges=cfg["edges"])
                it.update(seg=torch.from_numpy(seg), edges=torch.from_numpy(ei), eattr=torch.from_numpy(ea))
            items.append(it)
        b = collate(items)
        kw = {k2: b[k2].to(device) for k2 in ("seg", "edges", "eattr") if k2 in b}
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            p = torch.sigmoid(model(b["x"].to(device), **kw).float()).cpu().numpy()
        for (r, c), pi in zip(jobs[k:k + batch], p):
            acc[r:r + tile, c:c + tile] += pi * wgt
            den[r:r + tile, c:c + tile] += wgt
    return acc / np.maximum(den, 1e-6)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"], len(cfg["ch"]), cfg["base"], cfg["tile"], cfg["use_gcn"], cfg["use_transformer"])
    model.load_state_dict(ck["state"])
    return model.to(device), cfg, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--year", type=int, required=True)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck = load_ckpt(a.ckpt, device)
    prob = predict_year(model, a.year, cfg["ch"], cfg, device, tile=cfg["tile"])
    meta = load_meta()
    valid = np.load(PROC / f"dyn_{a.year}.npy", mmap_mode="r")[-1] > 0.5
    from pathlib import Path
    out = Path(a.ckpt).parent
    save_geotiff(out / f"prob_{a.year}.tif", np.where(valid, prob, np.nan), meta, nodata=np.nan)
    cls, q = susceptibility_classes(prob, valid)
    save_geotiff(out / f"classes_{a.year}.tif", cls, meta, nodata=0, dtype="uint8")
    print("saved", out, "class breaks", q)


if __name__ == "__main__":
    main()
