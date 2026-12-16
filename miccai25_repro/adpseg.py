"""Re-implementation of "Adapting Vision Foundation Models for Real-time Ultrasound Image Segmentation"
(Zhang et al., MICCAI 2025, arXiv:2503.24368) from the description in the paper.

Architecture (paper Fig. 1 / Sec. 3):
  (1) Hiera-L image encoder (SAM2 Hiera-L trunk + FPN neck, d_hiera = 256 at every scale), frozen, with a lightweight
      bottleneck adapter  Adapter(X) = GELU(X W_down + b_down) W_up + b_up + X   (r = d/4)  after every multi-scale
      attention block (the only trainable parameters of the encoder),
  (2) a frozen DINOv2 ViT-S/14 (d_dino = 384) whose patch features are bilinearly resized to every Hiera scale, projected
      to d_hiera channels with a linear layer and INTERLEAVED channel by channel with the Hiera features,
      F_n in R^{b x h_n x w_n x 2 d_hiera},
  (3) a hierarchical decoder (conv channels 256, 128, 64): at each scale, upsample the coarse map with a transposed conv,
      concatenate the finer feature, refine with a conv block; a final head (upsampling + convs) gives full-resolution
      logits.

Things the paper does not specify and that were chosen here (documented in README_repro.md):
  - adapter placed at the output of each Hiera block, W_up zero-initialised (adapter = identity at init),
  - the SAM2 FPN neck is kept frozen, all four Hiera scales (strides 4, 8, 16, 32) are used,
  - one shared linear DINOv2 projection, BatchNorm+ReLU conv blocks, bilinear upsampling in the final head.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "stubs"), os.path.join(HERE, "third_party", "sam2"), os.path.join(HERE, "third_party", "dinov2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from sam2.modeling.backbones.hieradet import Hiera  # noqa: E402
from sam2.modeling.backbones.image_encoder import FpnNeck, ImageEncoder  # noqa: E402
from sam2.modeling.position_encoding import PositionEmbeddingSine  # noqa: E402
from dinov2.models.vision_transformer import vit_small  # noqa: E402

# sam2/__init__.py initialises a global Hydra instance on import; clear it so that the repo's own Hydra config
# loading (pix2repv2.utils) can initialise again.
from hydra.core.global_hydra import GlobalHydra  # noqa: E402

GlobalHydra.instance().clear()

SAM2_HIERA_L = os.path.join(HERE, "weights", "sam2_hiera_large.pt")
DINOV2_VITS14 = os.path.join(HERE, "weights", "dinov2_vits14_pretrain.pth")


class Adapter(nn.Module):
    """Bottleneck adapter, Eq. (1) of the paper. Input/output (B, H, W, d)."""

    def __init__(self, d: int, ratio: int = 4):
        super().__init__()
        r = d // ratio
        self.down = nn.Linear(d, r)
        self.up = nn.Linear(r, d)
        self.act = nn.GELU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.act(self.down(x)) @ self.up.weight.t() + self.up.bias + x


class AdaptedBlock(nn.Module):
    """Frozen Hiera MultiScaleBlock followed by a trainable adapter."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block
        self.adapter = Adapter(block.dim_out)

    def forward(self, x):
        return self.adapter(self.block(x))


def build_sam2_hiera_l_encoder(load_weights: bool = True) -> ImageEncoder:
    trunk = Hiera(
        embed_dim=144, num_heads=2, stages=(2, 6, 36, 4), global_att_blocks=(23, 33, 43),
        window_pos_embed_bkg_spatial_size=(7, 7), window_spec=(8, 4, 16, 8),
    )
    neck = FpnNeck(
        position_encoding=PositionEmbeddingSine(num_pos_feats=256, normalize=True, scale=None, temperature=10000),
        d_model=256, backbone_channel_list=[1152, 576, 288, 144], fpn_top_down_levels=[2, 3], fpn_interp_model="nearest",
    )
    enc = ImageEncoder(trunk=trunk, neck=neck, scalp=0)  # scalp=0: keep all 4 scales (SAM2 drops the coarsest)
    if load_weights:
        sd = torch.load(SAM2_HIERA_L, map_location="cpu", weights_only=True)["model"]
        sd = {k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")}
        missing, unexpected = enc.load_state_dict(sd, strict=False)
        assert not [m for m in missing if "adapter" not in m], missing
        assert not unexpected, unexpected
    return enc


def build_dinov2_vits14(load_weights: bool = True) -> nn.Module:
    m = vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
    if load_weights:
        m.load_state_dict(torch.load(DINOV2_VITS14, map_location="cpu", weights_only=True), strict=True)
    return m


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class HierarchicalDecoder(nn.Module):
    """Coarse-to-fine decoder over 4 scales (strides 32,16,8,4), channels (256,128,64), + full-resolution head."""

    def __init__(self, c_in: int = 512, channels=(256, 128, 64), n_classes: int = 3):
        super().__init__()
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        prev = c_in
        for c in channels:
            self.ups.append(nn.ConvTranspose2d(prev, c, kernel_size=2, stride=2))
            self.blocks.append(conv_block(c + c_in, c))
            prev = c
        self.head = nn.Sequential(  # stride 4 -> stride 1
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(prev, prev, 3, padding=1, bias=False), nn.BatchNorm2d(prev), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(prev, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, n_classes, 1),
        )

    def forward(self, feats):  # feats: [F1 (stride 4), F2, F3, F4 (stride 32)], each (B, c_in, h, w)
        x = feats[-1]
        for up, block, skip in zip(self.ups, self.blocks, reversed(feats[:-1])):
            x = up(x)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)


def interleave(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) x2 -> (B, 2C, H, W) with channels a0, b0, a1, b1, ..."""
    B, C, H, W = a.shape
    return torch.stack([a, b], dim=2).reshape(B, 2 * C, H, W)


class AdpSeg(nn.Module):
    def __init__(self, n_classes: int = 3, load_weights: bool = True, use_dino: bool = True, interleave_dino: bool = True,
                 use_adapters: bool = True):
        super().__init__()
        self.encoder = build_sam2_hiera_l_encoder(load_weights)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if use_adapters:
            blocks = self.encoder.trunk.blocks
            for i in range(len(blocks)):
                blocks[i] = AdaptedBlock(blocks[i])
        self.use_dino, self.interleave_dino = use_dino, interleave_dino
        c_feat = 256
        if use_dino:
            self.dino = build_dinov2_vits14(load_weights)
            for p in self.dino.parameters():
                p.requires_grad_(False)
            self.proj = nn.Conv2d(384, 256, 1)  # W_proj, b_proj (one shared linear projection)
            c_feat = 512 if interleave_dino else 512  # interleave or concatenate: both give 2 d_hiera channels
        self.decoder = HierarchicalDecoder(c_in=c_feat, n_classes=n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()  # frozen foundation encoders stay in eval mode (no dropout / drop-path)
        if self.use_dino:
            self.dino.eval()
        return self

    def trainable_state_dict(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        bufs = {n for n, _ in self.named_buffers() if n.startswith("decoder.")}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in names or k in bufs}

    def forward(self, x):  # x: (B, 1 or 3, H, W) in [0, 1]
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        feats = self.encoder(x)["backbone_fpn"]  # [stride 4, 8, 16, 32], each (B, 256, h, w)
        if self.use_dino:
            B, _, H, W = x.shape
            d = self.dino.forward_features(x)["x_norm_patchtokens"]  # (B, hw, 384)
            d = d.transpose(1, 2).reshape(B, 384, H // 14, W // 14)
            d = self.proj(d)
            fused = []
            for f in feats:
                dr = F.interpolate(d, size=f.shape[-2:], mode="bilinear", align_corners=False)
                fused.append(interleave(f, dr) if self.interleave_dino else torch.cat([f, dr], dim=1))
            feats = fused
        else:
            feats = [torch.cat([f, f], dim=1) for f in feats]
        return self.decoder(feats)


if __name__ == "__main__":
    m = AdpSeg(load_weights=True).cuda()
    n_all = sum(p.numel() for p in m.parameters())
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"params total {n_all/1e6:.1f}M, trainable {n_tr/1e6:.2f}M ({100*n_tr/n_all:.1f}%)")
    x = torch.rand(2, 1, 224, 224).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    print("out", tuple(y.shape))
