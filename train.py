"""Step 3: train U-Net or the hybrid CNN+GCN+Transformer.

    python train.py --model unet --name unet
    python train.py --model hybrid --name hybrid                       # full model, hydro edges
    python train.py --model hybrid --edges plain --name hybrid_plain   # ablation: plain adjacency edges
    python train.py --model hybrid --no-gcn --name cnn_tr              # ablation: CNN + Transformer
    python train.py --model hybrid --no-transformer --name cnn_gcn     # ablation: CNN + GCN
    python train.py --model hybrid --drop jrc --name hybrid_no_jrc     # ablation: band group removed

Model selection on val blocks of the training years; final numbers on 2024 (never trained on).
"""
import argparse, json, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import OUT, PROC, TRAIN_YEARS, TEST_YEAR, SEED
from common import load_meta, select_channels, metrics, fmt, save_geotiff, susceptibility_classes
from dataset import FloodTiles, collate, graph_channel_index
from models import build_model, focal_dice_loss
from predict import predict_year


def evaluate(model, loader, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for b in loader:
            kw = {k: b[k].to(device) for k in ("seg", "edges", "eattr") if k in b}
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                p = torch.sigmoid(model(b["x"].to(device), **kw).float()).cpu().numpy()
            y = b["y"].numpy()
            m = y >= 0
            P.append(p[m][::4]); Y.append(y[m][::4])
    return metrics(np.concatenate(Y), np.concatenate(P))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["unet", "hybrid"], default="hybrid")
    ap.add_argument("--name", default=None)
    ap.add_argument("--edges", choices=["hydro", "plain"], default="hydro")
    ap.add_argument("--no-gcn", action="store_true")
    ap.add_argument("--no-transformer", action="store_true")
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=250, help="training batches per epoch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-tiles", type=int, default=300)
    ap.add_argument("--patience", type=int, default=8)
    a = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_meta()
    ch, names = select_channels(meta, a.drop)
    use_gcn = a.model == "hybrid" and not a.no_gcn
    cfg = {"model": a.model, "ch": ch, "bands": names, "base": a.base, "tile": a.tile, "edges": a.edges,
           "use_gcn": use_gcn, "use_transformer": a.model == "hybrid" and not a.no_transformer, "drop": a.drop}
    name = a.name or a.model
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    gidx = graph_channel_index(meta) if use_gcn else None

    tr = FloodTiles(TRAIN_YEARS, 0, ch, a.tile, train=True, samples=a.steps * a.batch, graph=use_gcn,
                    edges=a.edges, gidx=gidx)
    va = FloodTiles(TRAIN_YEARS, 1, ch, a.tile, train=False, graph=use_gcn, edges=a.edges, gidx=gidx,
                    max_tiles=a.val_tiles)
    print(f"device {device} | {len(names)} bands | train tile pool {len(tr.items)} | val tiles {len(va)}")
    dl_tr = DataLoader(tr, a.batch, collate_fn=collate, num_workers=a.workers, persistent_workers=a.workers > 0)
    dl_va = DataLoader(va, a.batch, collate_fn=collate, num_workers=a.workers, persistent_workers=a.workers > 0)

    model = build_model(a.model, len(ch), a.base, a.tile, cfg["use_gcn"], cfg["use_transformer"]).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | cfg {json.dumps({k: v for k, v in cfg.items() if k not in ('ch', 'bands')})}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, bad, log = -1, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for b in dl_tr:
            kw = {k: b[k].to(device) for k in ("seg", "edges", "eattr") if k in b}
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logit = model(b["x"].to(device, non_blocking=True), **kw)
            loss = focal_dice_loss(logit, b["y"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        vm = evaluate(model, dl_va, device)
        log.append({"epoch": ep, "loss": tot / a.steps, **{k: vm[k] for k in ("auc_roc", "auc_pr", "f1", "iou")}})
        flag = ""
        if vm["auc_pr"] > best:
            best, bad, flag = vm["auc_pr"], 0, " *"
            torch.save({"cfg": cfg, "state": model.state_dict(), "val": vm, "epoch": ep}, out / "best.pt")
        else:
            bad += 1
        print(f"ep {ep:2d} loss {tot / a.steps:.4f} | val {fmt(vm)} | {time.time() - t0:.0f}s{flag}", flush=True)
        if bad >= a.patience:
            print("early stop"); break

    # ---------------- final evaluation with the best checkpoint
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state"])
    res = {"cfg": {k: v for k, v in cfg.items() if k != "ch"}, "log": log}
    res["val"] = evaluate(model, dl_va, device)
    thr = res["val"]["thr"]
    split = np.load(PROC / "split.npy")
    lab = np.load(PROC / f"label_{TEST_YEAR}.npy")
    prob = predict_year(model, TEST_YEAR, ch, cfg, device, tile=a.tile)
    m = (lab >= 0) & (split == 2)
    res["test_2024_testblocks"] = metrics(lab[m], prob[m], thr)
    m = lab >= 0
    res["test_2024_all"] = metrics(lab[m], prob[m], thr)
    print("val                                ", fmt(res["val"]))
    print("TEST 2024, test blocks (headline)  ", fmt(res["test_2024_testblocks"]))
    print("test 2024, all blocks              ", fmt(res["test_2024_all"]))
    valid = np.load(PROC / f"dyn_{TEST_YEAR}.npy", mmap_mode="r")[-1] > 0.5
    save_geotiff(out / f"prob_{TEST_YEAR}.tif", np.where(valid, prob, np.nan), meta, nodata=np.nan)
    cls, q = susceptibility_classes(prob, valid)
    save_geotiff(out / f"classes_{TEST_YEAR}.tif", cls, meta, nodata=0, dtype="uint8")
    res["class_breaks"] = q.tolist()
    with open(out / "results.json", "w") as f:
        json.dump(res, f, indent=1)
    print("saved ->", out)


if __name__ == "__main__":
    main()
