"""EXPLORATORY: frozen DINOv3 branch added to the segmentation head at fine-tuning (finetuning.fusion_teacher=dino3).

logits = OutConv(backbone features) + upsample(1x1 conv(BatchNorm(DINOv3 tokens))), the second term zero-initialised, so the
model starts identical to the one without the branch. This is a 1x1 conv on the concatenated features, applied at token
resolution to save memory. DINOv3 gets the image upright (our arrays are width-first), centred on a square canvas, as in
the training padding. Its weights are never saved in the checkpoint.

mode="mid" (finetuning.fusion_mode=mid): instead, the normalised tokens go through a zero-initialised 1x1 conv and are
added to the U-Net encoder features at stride 8 (the tokens' own stride), before down4, so they pass through the
bottleneck, the skip and the decoder (see Pix2Repv2FinetuningModule._backbone_mid).
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

CANVAS, SIZE, MODEL = 448, 896, "facebook/dinov3-vitb16-pretrain-lvd1689m"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Dino3Branch(nn.Module):
    def __init__(self, n_classes: int, mode: str = "late", channels: int | None = None):
        super().__init__()
        extra = os.path.join(REPO, ".pylib_tf")
        if extra not in sys.path:
            sys.path.append(extra)  # appended: the venv packages keep priority
        from transformers import AutoModel

        teacher = AutoModel.from_pretrained(MODEL, local_files_only=True).eval().requires_grad_(False)
        self._teacher = [teacher]  # in a list on purpose: not a submodule, so not trained or saved
        self.skip = 1 + int(getattr(teacher.config, "num_register_tokens", 0) or 0)
        dim = teacher.config.hidden_size
        self.norm = nn.BatchNorm2d(dim)
        assert mode in ("late", "mid"), mode
        self.mode = mode
        if mode == "late":
            self.head = nn.Conv2d(dim, n_classes, kernel_size=1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        else:
            self.adapter = nn.Conv2d(dim, channels, kernel_size=1)
            nn.init.zeros_(self.adapter.weight)
            nn.init.zeros_(self.adapter.bias)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _low(self, canvas: torch.Tensor) -> torch.Tensor:  # square upright canvas (B,1,S,S) -> class maps at token size
        return self.head(self._tokens(canvas))

    def _tokens(self, canvas: torch.Tensor) -> torch.Tensor:  # -> normalised tokens (B,768,56,56)
        teacher = self._teacher[0]
        if next(teacher.parameters()).device != canvas.device:
            teacher.to(canvas.device)
        g = SIZE // 16
        with torch.no_grad():
            out = []
            for part in canvas.split(4):  # small chunks to fit 16 GB GPUs
                part = F.interpolate(part.float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
                part = (part.expand(-1, 3, -1, -1) - self.mean) / self.std
                tokens = teacher(pixel_values=part).last_hidden_state[:, self.skip:]
                out.append(F.normalize(tokens, dim=-1).transpose(1, 2).reshape(len(part), -1, g, g))
            tokens = torch.cat(out)
        return self.norm(tokens.clone())

    def whole(self, images: torch.Tensor):
        """Whole images (B,1,W,H) in [0,1] -> (upright canvas, sampling grid (B,W,H,2)), as forward_context expects."""
        up = images.transpose(2, 3).float()  # (B,1,H,W), upright
        h, w = up.shape[2:]
        side = max(CANVAS, h, w)
        top, left = (side - h) // 2, (side - w) // 2
        canvas = F.pad(up, (left, side - w - left, top, side - h - top))
        ys = (torch.arange(h, device=images.device) + top + 0.5) / side * 2 - 1
        xs = (torch.arange(w, device=images.device) + left + 0.5) / side * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None].expand(len(images), -1, -1, -1)
        return canvas, grid.transpose(1, 2)

    def inject(self, canvas: torch.Tensor, grid: torch.Tensor, stride: int = 8) -> torch.Tensor:
        """mid mode: features to add to the U-Net map at `stride`; each cell samples the tokens at its block centre."""
        cell = F.avg_pool2d(grid.permute(0, 3, 1, 2).float(), stride).permute(0, 2, 3, 1)
        feats = F.grid_sample(self._tokens(canvas), cell, mode="bilinear", padding_mode="border", align_corners=False)
        return self.adapter(feats)

    def forward_context(self, canvas: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Patch training: the teacher reads the whole frame, each patch pixel samples it at its own position."""
        low = self._low(canvas)
        return F.grid_sample(low, grid.to(low.dtype), mode="bilinear", padding_mode="border", align_corners=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,1,W,H) in [0,1] -> logits (B,C,W,H)
        return self.forward_context(*self.whole(images))


class FrozenTeacherBranch(nn.Module):
    """EXPLORATORY, linear probe only: frozen external model (any of explore_screen.load_teacher) + one linear head per feature map.

    The whole image is stretched to fill a square canvas (side = max(h, w), so a 128 x 128 resized frame fills the model input),
    the model runs on it, each feature map is L2-normalised per position, BatchNorm + zero-initialised 1x1 conv give class logits
    at the map's resolution, which are bilinearly sampled at every image pixel and summed. Linear in the frozen features.
    """

    mode = "late"

    def __init__(self, n_classes: int, name: str):
        super().__init__()
        for extra in (os.path.join(REPO, ".pylib_tf"), os.path.join(REPO, ".pylib_dl")):
            if extra not in sys.path:
                sys.path.append(extra)  # appended: the venv packages keep priority
        from scripts.cardiac.experiments.explore_screen import load_teacher

        self.name = name
        self.side, self.imagenet, run = load_teacher(name, torch.device("cpu"))
        self._run = [run]  # not a submodule: frozen, not saved
        mod = [m for m in gc_modules_of(run)]
        self._models = mod
        with torch.no_grad():
            probe = run(self._prep(torch.zeros(1, 1, 64, 64)))
        dims = [p.shape[1] for p in probe]
        self.norms = nn.ModuleList(nn.BatchNorm2d(d) for d in dims)
        self.heads = nn.ModuleList(nn.Conv2d(d, n_classes, kernel_size=1) for d in dims)
        for h in self.heads:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _prep(self, canvas: torch.Tensor) -> torch.Tensor:  # (B,1,s,s) in [0,1] -> model input (B,3,S,S)
        x = F.interpolate(canvas.float(), size=(self.side, self.side), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        if self.imagenet:
            m = getattr(self, "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)).to(x.device)
            s = getattr(self, "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)).to(x.device)
            x = (x - m) / s
        return x

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # (B,1,W,H) in [0,1] -> logits (B,C,W,H)
        for m in self._models:
            if next(m.parameters()).device != images.device:
                m.to(images.device)
        up = images.transpose(2, 3).float()  # upright (B,1,H,W)
        h, w = up.shape[2:]
        side = max(h, w)
        top, left = (side - h) // 2, (side - w) // 2
        canvas = F.pad(up, (left, side - w - left, top, side - h - top))
        ys = (torch.arange(h, device=images.device) + top + 0.5) / side * 2 - 1
        xs = (torch.arange(w, device=images.device) + left + 0.5) / side * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None].expand(len(images), -1, -1, -1)
        return self._logits(canvas, grid).transpose(2, 3)

    def forward_context(self, canvas: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """Patch training (data.camus.full_context): the model reads the whole upright frame (B,1,S,S); every patch pixel
        samples the class maps at its own position (grid (B,W,H,2), as Dino3Branch.forward_context) -> logits (B,C,W,H)."""
        for m in self._models:
            if next(m.parameters()).device != canvas.device:
                m.to(canvas.device)
        return self._logits(canvas, grid)

    def _logits(self, canvas: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            maps = [[] for _ in self.heads]
            for part in canvas.split(4):
                for i, f in enumerate(self._run[0](self._prep(part))):
                    maps[i].append(F.normalize(f.float(), dim=1))
            maps = [torch.cat(m) for m in maps]
        logits = 0
        for m, bn, hd in zip(maps, self.norms, self.heads):
            low = hd(bn(m.clone()))
            logits = logits + F.grid_sample(low, grid.to(low.dtype), mode="bilinear", padding_mode="border", align_corners=False)
        return logits


def gc_modules_of(fn) -> list:
    """The nn.Modules a teacher closure uses (so they can be moved to the right device lazily)."""
    out = []
    for cell in (fn.__closure__ or ()):
        v = cell.cell_contents
        if isinstance(v, nn.Module):
            out.append(v)
        elif callable(v) and getattr(v, "__self__", None) is not None and isinstance(v.__self__, nn.Module):
            out.append(v.__self__)
    if not out and getattr(fn, "__self__", None) is not None and isinstance(fn.__self__, nn.Module):
        out.append(fn.__self__)
    return out


def build_fusion(cfg, n_classes: int, channels=None):
    """finetuning.fusion_teacher: 'dino3' (+ finetuning.fusion_fit false) keeps the original Dino3Branch (fixed 448 canvas);
    otherwise (another model, or fusion_fit=true) the generic FrozenTeacherBranch (image fills the canvas)."""
    t = cfg.finetuning.fusion_teacher
    if t == "dino3" and not cfg.finetuning.get("fusion_fit"):
        mode = cfg.finetuning.get("fusion_mode") or "late"
        return Dino3Branch(n_classes, mode=mode, channels=channels)
    return FrozenTeacherBranch(n_classes, t)
