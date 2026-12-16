"""EXPLORATORY plug-and-play modules for fine-tuning a pretrained Pix2Rep U-Net (all off by default).

Every module is an exact identity at initialisation (zero-initialised gates), so the fine-tuned model starts from the
same function as the plain pretrained backbone + head, and the module only contributes what it learns to.

* SelfPrototypeRefinement (finetuning.plugin_spr=true)
    The dense SSL features are strongly class-clustered (frozen kNN 89%). After the head, per-image class prototypes
    are computed from the current prediction (soft-assignment-weighted mean of the L2-normalised pixel features), and
    each pixel's cosine similarity to its image's prototypes is added to the logits:
        logits <- logits + alpha_k * tau * cos(f_i, P_k(image)),   alpha zero-initialised, tau learnable (init 10).
    Repeated `iters` times. It adapts the decision rule to each test image (its own appearance/contrast), using the
    image's own confident pixels: a per-image, test-time "in-context" correction learnt end-to-end.

* FrozenTwin (finetuning.plugin_twin=true)
    A frozen copy of the pretrained backbone (weights copied at the start of fine-tuning, BN statistics frozen) runs in
    parallel; its features are added to the fine-tuned features through a per-channel gate initialised at 0:
        feats <- feats_ft + g * feats_frozen.
    Fine-tuning on 16 images moves the backbone (4-7% of the weights after rescaling); the twin keeps the generic SSL
    features available to the head, so the model can choose per channel between adapted and original features.

* FeatureAffinityPropagation (finetuning.plugin_fap=true)
    A learnt, feature-guided local smoothing of the class probabilities (a light, end-to-end CRF-like step): features
    are projected to 16-d (1x1 conv), affinities to the 5x5 neighbours at dilation 2 are softmax(tau * cos), and the
    neighbour-averaged probabilities are added to the logits through a zero-initialised per-class gate:
        logits <- logits + beta_k * log(sum_j w_ij p_j).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfPrototypeRefinement(nn.Module):
    def __init__(self, n_classes: int, iters: int = 2, pool: int = 4):
        super().__init__()
        self.iters, self.pool = iters, pool
        self.alpha = nn.Parameter(torch.zeros(n_classes))
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, feats: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        f = F.normalize(feats.float(), dim=1)
        fp = F.avg_pool2d(f, self.pool, ceil_mode=True).flatten(2)  # (B, C, n)
        a = self.alpha.view(1, -1, 1, 1) * self.log_tau.exp()
        out = logits.float()
        for _ in range(self.iters):
            pp = F.avg_pool2d(out.softmax(1), self.pool, ceil_mode=True).flatten(2)  # (B, K, n)
            proto = torch.einsum("bkn,bcn->bkc", pp, fp) / pp.sum(-1, keepdim=True).clamp_min(1e-6)
            proto = F.normalize(proto, dim=-1)
            sim = torch.einsum("bkc,bchw->bkhw", proto, f)
            out = out + a * sim
        return out.to(logits.dtype)


class FrozenTwin(nn.Module):
    def __init__(self, twin: nn.Module, channels: int):
        super().__init__()
        self.twin = twin
        for p in self.twin.parameters():
            p.requires_grad = False
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.initialised = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.twin.eval()  # BN statistics always frozen
        return self

    def forward(self, images: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            ft = self.twin(images)
        return feats + self.gate * ft


class FeatureAffinityPropagation(nn.Module):
    def __init__(self, channels: int, n_classes: int, dim: int = 16, k: int = 5, dilation: int = 2):
        super().__init__()
        self.k, self.d = k, dilation
        self.proj = nn.Conv2d(channels, dim, 1)
        self.beta = nn.Parameter(torch.zeros(n_classes))
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, feats: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        B, K, H, W = logits.shape
        pad = self.d * (self.k // 2)
        e = F.normalize(self.proj(feats), dim=1)  # (B, D, H, W)
        en = F.unfold(e, self.k, dilation=self.d, padding=pad).view(B, e.shape[1], self.k * self.k, H, W)
        aff = (e.unsqueeze(2) * en).sum(1) * self.log_tau.exp()  # (B, k*k, H, W)
        valid = F.unfold(torch.ones(1, 1, H, W, device=e.device, dtype=e.dtype), self.k, dilation=self.d, padding=pad).view(1, self.k * self.k, H, W)
        w = (aff.masked_fill(valid == 0, -1e4)).softmax(1)
        p = logits.softmax(1)
        pn = F.unfold(p, self.k, dilation=self.d, padding=pad).view(B, K, self.k * self.k, H, W)
        q = (pn * w.unsqueeze(1)).sum(2)  # (B, K, H, W)
        return logits + self.beta.view(1, -1, 1, 1) * q.clamp_min(1e-6).log()


class ImprintedPrototypeHead(nn.Module):
    """EXPLORATORY (finetuning.plugin_imprint=M): replaces the randomly initialised 1x1 head by a cosine classifier
    with M prototypes per class, IMPRINTED from the labelled training patches before fine-tuning starts (k-means on
    the L2-normalised pixel features of each class, through the pretrained backbone):
        logits_k(x) = logsumexp_m( tau * cos(f(x), P_km) ),   tau learnable (init 10), P learnable.
    The head starts at the in-context (nearest-prototype) solution instead of a random one, which matters when the
    whole fine-tuning has ~80 optimizer steps; multiple prototypes capture multi-modal classes (background inside /
    outside the cone, myocardium septum / lateral wall)."""

    def __init__(self, channels: int, n_classes: int, m: int = 4):
        super().__init__()
        self.K, self.M = n_classes, m
        self.protos = nn.Parameter(F.normalize(torch.randn(n_classes * m, channels), dim=1))
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
        self.register_buffer("imprinted", torch.tensor(0))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        f = F.normalize(feats, dim=1)
        p = F.normalize(self.protos, dim=1)
        cos = torch.einsum("bchw,nc->bnhw", f, p) * self.log_tau.exp()  # (B, K*M, H, W)
        B, _, H, W = cos.shape
        return cos.view(B, self.K, self.M, H, W).logsumexp(2)

    @torch.no_grad()
    def imprint(self, feats_by_class: list[torch.Tensor], iters: int = 20):
        """feats_by_class[k]: (N_k, C) normalised features of class k; k-means (cosine) with M centres per class."""
        out = []
        for k, X in enumerate(feats_by_class):
            X = F.normalize(X.float(), dim=1)
            g = torch.Generator().manual_seed(k)
            c = X[torch.randperm(len(X), generator=g)[: self.M]].clone()
            while len(c) < self.M:  # fewer points than centres
                c = torch.cat([c, c[:1]])
            for _ in range(iters):
                a = (X @ c.T).argmax(1)
                for j in range(self.M):
                    if (a == j).any():
                        c[j] = F.normalize(X[a == j].mean(0), dim=0)
            out.append(c)
        self.protos.copy_(torch.cat(out).to(self.protos))
        self.imprinted.fill_(1)
