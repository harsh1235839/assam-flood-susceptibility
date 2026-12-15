"""Models: U-Net baseline and the hybrid CNN + GCN + Transformer.

Hybrid (FloodHybrid):
  CNN    U-Net encoder, 5 levels (1, 1/2, 1/4, 1/8, 1/16)
  GCN    SLIC superpixels at 1/4 resolution are graph nodes (features = mean-pooled level-3 CNN features).
         Edges join touching superpixels; each edge is gated by an MLP on hydrological attributes
         (elevation drop, HAND drop, shared river channel, contact length), so information flows
         preferentially downhill / along channels. edges="plain" in the dataset gives the ablation.
         Node outputs are scattered back to pixels and fused into the level-3 skip.
  Transf Transformer encoder over the 1/16 bottleneck tokens (global context across the tile).
  Dec    U-Net decoder -> 1-channel flood logit.
Switches use_gcn / use_transformer give the CNN, CNN+GCN, CNN+Transformer and full ablations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, i, o, drop=0.0):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Dropout2d(drop) if drop else nn.Identity(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, cin, base):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.ch = ch
        self.blocks = nn.ModuleList([ConvBlock(cin, ch[0])] +
                                    [ConvBlock(ch[i], ch[i + 1], drop=0.1 if i >= 2 else 0) for i in range(4)])

    def forward(self, x):
        feats = []
        for i, b in enumerate(self.blocks):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        return feats


class Decoder(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.conv = nn.ModuleList([ConvBlock(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, feats):
        x = feats[-1]
        for k, (up, conv) in enumerate(zip(self.up, self.conv)):
            skip = feats[3 - k]
            x = up(x)
            x = conv(torch.cat([x, skip], 1))
        return self.head(x).squeeze(1)


class UNet(nn.Module):
    def __init__(self, cin, base=32):
        super().__init__()
        self.enc = Encoder(cin, base)
        self.dec = Decoder(self.enc.ch)

    def forward(self, x, **_):
        return self.dec(self.enc(x))


class HydroGCNLayer(nn.Module):
    """Edge-gated graph convolution: h_i' = LN(h_i + GELU(W_s h_i + sum_j g_ij W_n h_j / sum_j g_ij)),
    g_ij = sigmoid(MLP(edge_attr_ij))."""

    def __init__(self, dim, edim=5):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(edim, 32), nn.GELU(), nn.Linear(32, 1))
        self.w_self, self.w_nb = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, ei, ea):
        src, dst = ei
        g = torch.sigmoid(self.gate(ea)).squeeze(-1)
        msg = self.w_nb(h)[src] * g[:, None]
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        deg = torch.zeros(h.size(0), device=h.device, dtype=h.dtype).index_add_(0, dst, g).clamp_min(1e-6)
        return self.norm(h + F.gelu(self.w_self(h) + agg / deg[:, None]))


class GraphBranch(nn.Module):
    def __init__(self, cin, dim=128, layers=3):
        super().__init__()
        self.inp = nn.Linear(cin, dim)
        self.layers = nn.ModuleList([HydroGCNLayer(dim) for _ in range(layers)])
        self.out = nn.Linear(dim, cin)

    def forward(self, f, seg, ei, ea):
        # f: (B, C, h, w) features; seg: (B, h, w) global node ids
        with torch.autocast(device_type=f.device.type, enabled=False):
            f = f.float()
            B, C, h, w = f.shape
            n = int(seg.max()) + 1
            flat = f.permute(0, 2, 3, 1).reshape(-1, C)
            sid = seg.reshape(-1)
            cnt = torch.zeros(n, device=f.device).index_add_(0, sid, torch.ones_like(sid, dtype=torch.float)).clamp_min(1)
            node = torch.zeros(n, C, device=f.device).index_add_(0, sid, flat) / cnt[:, None]
            hN = self.inp(node)
            for l in self.layers:
                hN = l(hN, ei, ea.float())
            back = self.out(hN)[sid].reshape(B, h, w, C).permute(0, 3, 1, 2)
        return back


class BottleneckTransformer(nn.Module):
    def __init__(self, cin, dim=256, heads=8, layers=2, grid=16):
        super().__init__()
        self.inp, self.out = nn.Conv2d(cin, dim, 1), nn.Conv2d(dim, cin, 1)
        self.pos = nn.Parameter(torch.zeros(1, dim, grid, grid))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.tr = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        B, _, h, w = x.shape
        t = self.inp(x)
        pos = self.pos if self.pos.shape[-2:] == (h, w) else F.interpolate(self.pos, (h, w), mode="bilinear",
                                                                          align_corners=False)
        t = (t + pos).flatten(2).transpose(1, 2)
        t = self.tr(t).transpose(1, 2).reshape(B, -1, h, w)
        return x + self.out(t)


class FloodHybrid(nn.Module):
    def __init__(self, cin, base=32, use_gcn=True, use_transformer=True, gcn_dim=128, gcn_layers=3,
                 tr_layers=2, tile=256):
        super().__init__()
        self.use_gcn, self.use_transformer = use_gcn, use_transformer
        self.enc = Encoder(cin, base)
        ch = self.enc.ch
        if use_gcn:
            self.gcn = GraphBranch(ch[2], gcn_dim, gcn_layers)
            self.fuse = nn.Sequential(nn.Conv2d(ch[2] * 2, ch[2], 1, bias=False), nn.BatchNorm2d(ch[2]),
                                      nn.ReLU(inplace=True))
        if use_transformer:
            self.tr = BottleneckTransformer(ch[4], layers=tr_layers, grid=tile // 16)
        self.dec = Decoder(ch)

    def forward(self, x, seg=None, edges=None, eattr=None, **_):
        f = self.enc(x)
        if self.use_transformer:
            f[4] = self.tr(f[4])
        if self.use_gcn:
            g = self.gcn(f[2], seg, edges, eattr)
            f[2] = self.fuse(torch.cat([f[2], g.to(f[2].dtype)], 1))
        return self.dec(f)


def build_model(name, cin, base=32, tile=256, use_gcn=True, use_transformer=True):
    if name == "unet":
        return UNet(cin, base)
    return FloodHybrid(cin, base, use_gcn=use_gcn, use_transformer=use_transformer, tile=tile)


def focal_dice_loss(logits, y, alpha=0.6, gamma=2.0, w_dice=1.0):
    m = y >= 0
    if m.sum() == 0:
        return logits.sum() * 0
    l, t = logits[m].float(), y[m].float()
    p = torch.sigmoid(l)
    bce = F.binary_cross_entropy_with_logits(l, t, reduction="none")
    pt = p * t + (1 - p) * (1 - t)
    focal = (((1 - pt) ** gamma) * bce * (alpha * t + (1 - alpha) * (1 - t))).mean()
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return 10 * focal + w_dice * dice
