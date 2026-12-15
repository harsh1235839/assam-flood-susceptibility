"""Tile dataset for the CNN / hybrid models, with optional superpixel graphs.

Each sample: x (C, T, T) float32, y (T, T) int64 (-1 ignore; pixels outside the requested split are -1),
and, for the hybrid model, a SLIC superpixel graph built at 1/4 resolution:
  seg   (T/4, T/4) int64   superpixel id per cell
  edges (2, E)     int64   directed edges between touching superpixels (both directions)
  eattr (E, 5)     float32 [1, d_elev, d_hand, both_on_river, log_contact]  ("hydro" edges)
                           [1, 0, 0, 0, 0]                                  ("plain" edges, ablation)
d_elev = elev(src) - elev(dst) > 0 means water would flow src -> dst.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from config import PROC, SEED

GRAPH_DS = 4  # graph lives at 1/4 resolution (encoder level 3)


def _open(y):
    st = np.load(PROC / "static.npy", mmap_mode="r")
    dy = np.load(PROC / f"dyn_{y}.npy", mmap_mode="r")
    lb = np.load(PROC / f"label_{y}.npy", mmap_mode="r")
    return st, dy, lb


def build_graph(x_full, gidx, n_segments=160, compactness=0.3, edges="hydro"):
    """x_full: (C, T, T) normalised tile (all channels). gidx: dict of channel indices."""
    from skimage.segmentation import slic
    C, T, _ = x_full.shape
    h = T // GRAPH_DS
    sm = x_full[:, :h * GRAPH_DS, :h * GRAPH_DS].reshape(C, h, GRAPH_DS, h, GRAPH_DS).mean((2, 4))
    feats = np.stack([sm[gidx["elevation"]], sm[gidx["hand_log"]], sm[gidx["twi"]], sm[gidx["VH"]]], -1)
    seg = slic(feats.astype(np.float64), n_segments=n_segments, compactness=compactness,
               channel_axis=-1, start_label=0, enforce_connectivity=True)
    n = int(seg.max()) + 1
    # touching pairs (4-neighbourhood)
    a = np.concatenate([seg[:, :-1].ravel(), seg[:-1, :].ravel()])
    b = np.concatenate([seg[:, 1:].ravel(), seg[1:, :].ravel()])
    k = a != b
    a, b = a[k], b[k]
    pairs = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)])
    uniq, contact = np.unique(pairs, axis=0, return_counts=True)
    ei = uniq.T.copy() if len(uniq) else np.zeros((2, 0), np.int64)
    if edges == "plain" or ei.shape[1] == 0:
        ea = np.zeros((ei.shape[1], 5), np.float32)
        ea[:, 0] = 1
    else:
        cnt = np.bincount(seg.ravel(), minlength=n).clip(1)
        mean = lambda img: np.bincount(seg.ravel(), img.ravel(), minlength=n) / cnt
        elev, hand = mean(sm[gidx["elevation"]]), mean(sm[gidx["hand_log"]])
        river = np.bincount(seg.ravel(), (sm[gidx["log10_upa"]] > gidx["river_thr"]).ravel(), minlength=n) > 0
        s, d = ei
        ea = np.stack([np.ones(len(s)), elev[s] - elev[d], hand[s] - hand[d],
                       (river[s] & river[d]).astype(float), np.log1p(contact)], 1).astype(np.float32)
    return seg.astype(np.int64), ei.astype(np.int64), ea


class FloodTiles(Dataset):
    """train=True: random weighted tiles (flood-rich tiles oversampled) + flips/rot90.
    train=False: fixed non-overlapping grid tiles of the requested split."""

    def __init__(self, years, split_id, ch, tile=256, train=True, samples=4000, graph=False,
                 edges="hydro", gidx=None, min_frac=0.2, max_tiles=None, seed=SEED):
        self.years, self.split_id, self.ch, self.T = list(years), split_id, np.asarray(ch), tile
        self.train, self.samples, self.graph, self.edges, self.gidx = train, samples, graph, edges, gidx
        self.split = np.load(PROC / "split.npy")
        self._cache = {}
        rng = np.random.default_rng(seed)
        stride = tile // 4 if train else tile
        items, w = [], []
        for y in self.years:
            lab = np.load(PROC / f"label_{y}.npy")
            ok = ((lab >= 0) & (self.split == split_id)).astype(np.int64)
            fl = ((lab == 1) & (self.split == split_id)).astype(np.int64)
            iok = np.pad(ok.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            ifl = np.pad(fl.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            H, W = lab.shape
            for r in range(0, H - tile + 1, stride):
                for c in range(0, W - tile + 1, stride):
                    box = lambda I: I[r + tile, c + tile] - I[r, c + tile] - I[r + tile, c] + I[r, c]
                    n = box(iok)
                    if n >= min_frac * tile * tile:
                        items.append((y, r, c))
                        w.append(1 + 4 * box(ifl) / n)
        self.items = items
        self.p = np.asarray(w) / np.sum(w)
        if not train and max_tiles and len(items) > max_tiles:
            self.items = [items[i] for i in sorted(rng.choice(len(items), max_tiles, replace=False))]

    def __len__(self):
        return self.samples if self.train else len(self.items)

    def _arrays(self, y):
        if y not in self._cache:          # opened lazily inside each worker (memmaps don't pickle well)
            self._cache[y] = _open(y)
        return self._cache[y]

    def __getitem__(self, i):
        if self.train:
            rng = np.random.default_rng()
            y, r, c = self.items[rng.choice(len(self.items), p=self.p)]
        else:
            y, r, c = self.items[i]
        st, dy, lb = self._arrays(y)
        T = self.T
        full = np.concatenate([st[:, r:r + T, c:c + T], dy[:, r:r + T, c:c + T]]).astype(np.float32)
        lab = np.array(lb[r:r + T, c:c + T], dtype=np.int64)
        lab[self.split[r:r + T, c:c + T] != self.split_id] = -1
        if self.train:
            k = rng.integers(4)
            full, lab = np.rot90(full, k, (1, 2)), np.rot90(lab, k)
            if rng.random() < 0.5:
                full, lab = full[:, :, ::-1], lab[:, ::-1]
            full, lab = np.ascontiguousarray(full), np.ascontiguousarray(lab)
        out = {"x": torch.from_numpy(full[self.ch]), "y": torch.from_numpy(lab), "meta": (y, r, c)}
        if self.graph:
            seg, ei, ea = build_graph(full, self.gidx, edges=self.edges)
            out.update(seg=torch.from_numpy(seg), edges=torch.from_numpy(ei), eattr=torch.from_numpy(ea))
        return out


def collate(batch):
    out = {"x": torch.stack([b["x"] for b in batch]), "y": torch.stack([b["y"] for b in batch]),
           "meta": [b["meta"] for b in batch]}
    if "seg" in batch[0]:
        segs, eis, eas, nn, off = [], [], [], [], 0
        for b in batch:
            n = int(b["seg"].max()) + 1
            segs.append(b["seg"] + off)
            eis.append(b["edges"] + off)
            eas.append(b["eattr"])
            nn.append(n)
            off += n
        out.update(seg=torch.stack(segs), edges=torch.cat(eis, 1), eattr=torch.cat(eas), n_nodes=torch.tensor(nn))
    return out


def graph_channel_index(meta):
    names = meta["static_bands"] + meta["dyn_bands"]
    g = {k: names.index(k) for k in ["elevation", "hand_log", "twi", "VH", "log10_upa"]}
    m, s = meta["stats"]["log10_upa"]
    # export band is log10(1 + upstream area km2); >= 10 km2 counts as a river channel (normalised units)
    g["river_thr"] = (np.log10(11.0) - m) / s
    return g
