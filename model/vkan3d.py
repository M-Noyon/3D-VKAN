"""3D-VKAN: volumetric Mamba-KAN fusion network for multi-modal brain tumor segmentation.

Pure PyTorch (no mamba-ssm / CUDA extension needed).
  input : (B, M, D, H, W)  M modalities; a missing modality is an all-zero channel
  output: (B, out_channels, D, H, W) logits
Layout (channels for width=16)
  ModalityFusion   1/1   16   one stem per modality + a KAN gate that weights the available modalities
  encoder          1/1, 1/2   convolutional residual blocks (local detail)
                   1/4, 1/8   Volumetric Mamba blocks: selective state-space scan along the X, Y and Z axes, both directions
  bottleneck       1/16       3D KAN blocks (learnable B-spline activations)
  decoder          1/8, 1/4   3D KAN blocks
                   1/2, 1/1   convolutional residual blocks (KAN layers at these sizes do not fit in GPU memory)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

USE_CHECKPOINT = True   # recompute KAN / Mamba internals in backward to save GPU memory (switched off for two-GPU training)


class KANLinear(nn.Module):
    """Kolmogorov-Arnold layer: every input-output edge is a learnable 1-D function (SiLU base + B-spline)."""

    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, grid_range=(-3.0, 3.0)):
        super().__init__()
        self.in_features, self.out_features, self.k = in_features, out_features, spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + grid_range[0]
        self.register_buffer("grid", grid)                                   # (grid_size + 2k + 1,)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1 / math.sqrt(in_features))

    def b_splines(self, x):                                                  # (N, in) -> (N, in, grid_size + k)
        g = self.grid
        x = x.unsqueeze(-1)
        b = ((x >= g[:-1]) & (x < g[1:])).to(x.dtype)
        for k in range(1, self.k + 1):                                       # Cox-de Boor recursion
            b = ((x - g[:-(k + 1)]) / (g[k:-1] - g[:-(k + 1)]) * b[..., :-1]
                 + (g[k + 1:] - x) / (g[k + 1:] - g[1:-k]) * b[..., 1:])
        return b

    def _forward(self, x):
        shape = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):       # splines are computed in float32
            x = x.reshape(-1, self.in_features).float()
            out = F.linear(F.silu(x), self.base_weight) + F.linear(self.b_splines(x).flatten(1), self.spline_weight.flatten(1))
        return out.reshape(*shape[:-1], self.out_features)

    def forward(self, x):                                                    # (..., in) -> (..., out)
        if USE_CHECKPOINT and self.training and x.requires_grad:             # recompute in backward instead of storing: saves memory
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    @torch.no_grad()
    def edge_functions(self, n=200):
        """The learned 1-D function of every edge over the grid range: x (n,), phi (out, in, n)."""
        x = torch.linspace(self.grid[self.k].item(), self.grid[-self.k - 1].item() - 1e-4, n, device=self.grid.device)
        b = self.b_splines(x[:, None].expand(n, self.in_features))
        return x, self.base_weight[:, :, None] * F.silu(x) + torch.einsum("nib,oib->oin", b, self.spline_weight)


class TriAxialMamba(nn.Module):
    """Mamba selective state-space scan along each of the three volume axes, forward and backward.

    Every line of voxels along an axis is one sequence, so all lines are scanned in parallel and the
    recurrence h_t = exp(dt_t * A) * h_(t-1) + dt_t * B_t * x_t,  y_t = C_t . h_t + D * x_t  is exact.
    """

    def __init__(self, dim, d_state=8, expand=1):
        super().__init__()
        self.d_inner, self.d_state, self.dt_rank = dim * expand, d_state, max(math.ceil(dim / 16), 1)
        self.in_proj = nn.Linear(dim, 2 * self.d_inner, bias=False)
        self.dwconv = nn.Conv3d(self.d_inner, self.d_inner, 3, padding=1, groups=self.d_inner)
        n_scan = 6                                                           # 3 axes x 2 directions, own parameters each
        self.x_proj = nn.ModuleList(nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False) for _ in range(n_scan))
        self.dt_proj = nn.ModuleList(nn.Linear(self.dt_rank, self.d_inner) for _ in range(n_scan))
        a = torch.arange(1, d_state + 1, dtype=torch.float32).log().repeat(self.d_inner, 1)
        self.A_log = nn.ParameterList(nn.Parameter(a.clone()) for _ in range(n_scan))
        self.D = nn.ParameterList(nn.Parameter(torch.ones(self.d_inner)) for _ in range(n_scan))
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)
        for p in self.dt_proj:                                               # Mamba init: softplus(bias) in [1e-3, 1e-1]
            nn.init.uniform_(p.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            with torch.no_grad():
                p.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def _scan(self, seq, k):                                                 # (N, L, d) -> (N, L, d); plain reference version
        dt, b_in, c_out = self.x_proj[k](seq).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj[k](dt))                              # (N, L, d)
        a = -torch.exp(self.A_log[k].float())                                # (d, n)
        h = seq.new_zeros(seq.shape[0], self.d_inner, self.d_state)
        ys = []
        for i in range(seq.shape[1]):
            h = torch.exp(delta[:, i, :, None] * a) * h + (delta[:, i] * seq[:, i])[:, :, None] * b_in[:, i, None, :]
            ys.append((h * c_out[:, i, None, :]).sum(-1))
        return torch.stack(ys, 1) + seq * self.D[k]

    def _scan_group(self, seqs, ks):
        """The same recurrence as _scan for several scans at once. seqs (K, N, L, d), ks = their parameter sets."""
        dts, bs, cs = [], [], []
        for j, k in enumerate(ks):
            dt, b_in, c_out = self.x_proj[k](seqs[j]).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
            dts.append(F.softplus(self.dt_proj[k](dt))); bs.append(b_in); cs.append(c_out)
        delta, b_in, c_out = torch.stack(dts), torch.stack(bs), torch.stack(cs)       # (K,N,L,d), (K,N,L,n), (K,N,L,n)
        a = -torch.exp(torch.stack([self.A_log[k] for k in ks]).float())              # (K, d, n)
        decay = torch.exp(delta.unsqueeze(-1) * a[:, None, None])                     # (K, N, L, d, n)
        drive = (delta * seqs).unsqueeze(-1) * b_in.unsqueeze(-2)                     # (K, N, L, d, n)
        h = seqs.new_zeros(seqs.shape[0], seqs.shape[1], self.d_inner, self.d_state)
        hs = []
        for i in range(seqs.shape[2]):                                               # only two operations per step
            h = decay[:, :, i] * h + drive[:, :, i]
            hs.append(h)
        y = (torch.stack(hs, 2) * c_out.unsqueeze(-2)).sum(-1)                        # (K, N, L, d)
        return y + seqs * torch.stack([self.D[k] for k in ks])[:, None, None]

    def _run(self, seqs, ks):
        if USE_CHECKPOINT and self.training and seqs.requires_grad:          # recompute in backward instead of storing: saves memory
            return checkpoint(self._scan_group, seqs, ks, use_reentrant=False)
        return self._scan_group(seqs, ks)

    def forward(self, t):                                                    # (B, D, H, W, C)
        x, z = self.in_proj(t).chunk(2, dim=-1)
        x = F.silu(self.dwconv(x.permute(0, 4, 1, 2, 3))).permute(0, 2, 3, 4, 1)
        with torch.autocast(device_type=t.device.type, enabled=False):       # the scan is computed in float32
            x = x.float()
            scans = []                                                       # (sequences, parameter set, axis, shape, reversed)
            for ax in range(3):
                seq = x.movedim(1 + ax, 3)                                   # scanned axis -> sequence dimension
                shape = seq.shape
                seq = seq.reshape(-1, shape[3], shape[4])
                scans.append((seq, ax, ax, shape, False))
                scans.append((seq.flip(1), ax + 3, ax, shape, True))
            y = 0
            for length in sorted({sc[0].shape[1] for sc in scans}):          # axes of equal length are scanned together
                group = [sc for sc in scans if sc[0].shape[1] == length]
                out = self._run(torch.stack([sc[0] for sc in group]), tuple(sc[1] for sc in group))
                for j, (_, _, ax, shape, reverse) in enumerate(group):
                    o = out[j].flip(1) if reverse else out[j]
                    y = y + o.reshape(shape).movedim(3, 1 + ax)
            y = y / 6
        return self.out_proj(self.out_norm(y) * F.silu(z))


class MambaBlock(nn.Module):
    """Volumetric Mamba block (encoder): tri-axial Mamba for global context, then a small MLP; both residual."""

    def __init__(self, dim, d_state=8, mlp_ratio=2):
        super().__init__()
        self.norm1, self.mamba = nn.LayerNorm(dim), TriAxialMamba(dim, d_state)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):                                                    # (B, C, D, H, W)
        t = x.permute(0, 2, 3, 4, 1)
        t = t + self.mamba(self.norm1(t))
        t = t + self.mlp(self.norm2(t))
        return t.permute(0, 4, 1, 2, 3).contiguous()


class KANBlock(nn.Module):
    """3D KAN block (bottleneck / decoder): KAN layer -> depthwise 3x3x3 conv -> KAN layer, residual.

    light=True uses a single KAN layer (for the larger 1/4-resolution stage).
    """

    def __init__(self, dim, grid_size=5, light=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = KANLinear(dim, dim, grid_size)
        self.dwconv = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = None if light else nn.LayerNorm(dim)
        self.fc2 = None if light else KANLinear(dim, dim, grid_size)

    def forward(self, x):                                                    # (B, C, D, H, W)
        t = self.fc1(self.norm1(x.permute(0, 2, 3, 4, 1)))
        t = F.silu(self.dwconv(t.permute(0, 4, 1, 2, 3)))
        if self.fc2 is not None:
            t = self.fc2(self.norm2(t.permute(0, 2, 3, 4, 1))).permute(0, 4, 1, 2, 3)
        return x + t


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv3d(ch, ch, 3, padding=1, bias=False)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv3d(ch, ch, 3, padding=1, bias=False)

    def forward(self, x):
        y = self.c1(F.relu(self.n1(x), inplace=True))                       # in-place ReLU keeps full-resolution memory low
        return x + self.c2(F.relu(self.n2(y), inplace=True))


class ModalityFusion(nn.Module):
    """One stem per modality (grouped conv), then a KAN gate gives each available modality a weight (kept in last_weights)."""

    def __init__(self, n_modalities, modality_width, out_ch):
        super().__init__()
        self.m, self.w = n_modalities, modality_width
        ch = n_modalities * modality_width
        self.stem = nn.Conv3d(n_modalities, ch, 3, padding=1, groups=n_modalities, bias=False)   # no mixing between modalities
        self.norm = nn.GroupNorm(n_modalities, ch)                                                # normalised per modality
        self.gate = KANLinear(ch, n_modalities)
        self.fuse = nn.Conv3d(ch, out_ch, 1, bias=False)
        self.last_weights = None

    def forward(self, x):                                                    # (B, M, D, H, W)
        avail = x.flatten(2).abs().amax(-1) > 0                              # (B, M) modality present in this sample
        feats = F.relu(self.norm(self.stem(x)), inplace=True)                            # (B, M * w, D, H, W)
        desc = feats.mean((2, 3, 4)) * avail.repeat_interleave(self.w, 1)
        w = torch.softmax(self.gate(desc).float().masked_fill(~avail, float("-inf")), 1)
        w = torch.nan_to_num(w) * avail.sum(1, keepdim=True)                 # present modalities average to weight 1
        self.last_weights = w.detach()
        return self.fuse(feats * w.repeat_interleave(self.w, 1)[:, :, None, None, None].to(feats.dtype))


class VKAN3D(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, width=16, depths=(1, 2, 2), d_state=8, kan_grid=5, modality_width=8):
        """depths = (Mamba blocks at 1/4, Mamba blocks at 1/8, KAN blocks in the bottleneck)."""
        super().__init__()
        c = [width * 2 ** i for i in range(5)]                               # e.g. 16, 32, 64, 128, 256

        def down(i):
            return nn.Conv3d(c[i], c[i + 1], 3, stride=2, padding=1, bias=False)

        def up(i):
            return nn.Conv3d(c[i + 1], c[i], 1, bias=False)

        self.fusion = ModalityFusion(in_channels, modality_width, c[0])
        self.enc1 = ResBlock(c[0])
        self.down1, self.enc2 = down(0), ResBlock(c[1])
        self.down2 = down(1)
        self.enc3 = nn.Sequential(ResBlock(c[2]), *[MambaBlock(c[2], max(d_state // 2, 1)) for _ in range(depths[0])])
        self.down3 = down(2)
        self.enc4 = nn.Sequential(ResBlock(c[3]), *[MambaBlock(c[3], d_state) for _ in range(depths[1])])
        self.down4 = down(3)
        self.bottleneck = nn.Sequential(*[KANBlock(c[4], kan_grid) for _ in range(depths[2])])
        self.up4, self.dec4 = up(3), KANBlock(c[3], kan_grid)
        self.up3, self.dec3 = up(2), KANBlock(c[2], kan_grid, light=True)
        self.up2, self.dec2 = up(1), ResBlock(c[1])
        self.up1, self.dec1 = up(0), ResBlock(c[0])
        self.head = nn.Sequential(nn.GroupNorm(8, c[0]), nn.ReLU(inplace=True), nn.Conv3d(c[0], out_channels, 1))

    @staticmethod
    def _merge(upconv, deep, skip):
        return F.interpolate(upconv(deep), size=skip.shape[2:], mode="trilinear", align_corners=False) + skip

    def forward(self, x):
        e1 = self.enc1(self.fusion(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        b = self.bottleneck(self.down4(e4))
        d = self.dec4(self._merge(self.up4, b, e4))
        d = self.dec3(self._merge(self.up3, d, e3))
        d = self.dec2(self._merge(self.up2, d, e2))
        d = self.dec1(self._merge(self.up1, d, e1))
        return self.head(d)

    @property
    def modality_weights(self):
        """(B, M) gate weights of the last forward pass; 0 for a missing modality, present ones average to 1."""
        return self.fusion.last_weights
