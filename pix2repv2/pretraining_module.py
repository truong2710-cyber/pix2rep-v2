import copy
import os

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from pix2repv2.models import mlp
from pix2repv2.models.registry import build_backbone
from pix2repv2.utils import losses, utils


class Pix2Repv2PretrainingModule(L.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        flattened_cfg = utils.flatten_pretraining_cfg(cfg)
        self.save_hyperparameters(flattened_cfg)
        self.cfg = cfg

        # Backbone architecture
        self.backbone = build_backbone(self.cfg)

        # Projection head architecture
        channels_in = self.backbone.n_feature_maps
        channels_out = self.cfg.pretraining.n_feature_maps_mlp
        depth = self.cfg.pretraining.projection_head_depth
        assert depth >= 0 and isinstance(depth, int), (
            "projection_head_depth must be an int >= 0"
        )

        if depth == 0:
            self.projection_head = nn.Identity()
        else:
            # collect inner dims in order and slice to needed depth
            inner_dims = list()
            if hasattr(self.cfg.pretraining, "inner_dim_1"):
                inner_dims.append(self.cfg.pretraining.inner_dim_1)
            if hasattr(self.cfg.pretraining, "inner_dim_2"):
                inner_dims.append(self.cfg.pretraining.inner_dim_2)
            if hasattr(self.cfg.pretraining, "inner_dim_3"):
                inner_dims.append(self.cfg.pretraining.inner_dim_3)
            if hasattr(self.cfg.pretraining, "inner_dim_4"):
                inner_dims.append(self.cfg.pretraining.inner_dim_4)
            inner_dims = inner_dims[:depth]
            self.projection_head = mlp.ProjectionHead(
                channels_in=channels_in,
                channels_out=channels_out,
                inner_dims=inner_dims,
                norm_type=self.cfg.finetuning.in_context_proj_norm,
            )

        # ---- EXPLORATORY: DINO-cluster pixel weighting and JEPA-style masked latent prediction (off by default)
        pcfg = self.cfg.pretraining
        self.cluster_gamma = float(pcfg.get("cluster_gamma", 0.0))
        self.jepa_weight = float(pcfg.get("jepa_weight", 0.0))
        self.jepa_blocks = int(pcfg.get("jepa_blocks", 3))
        self.jepa_block_frac = float(pcfg.get("jepa_block_frac", 0.25))
        self.jepa_ema = float(pcfg.get("jepa_ema", 0.996))
        cdir = str(pcfg.get("cluster_dir", "") or "")
        self.register_buffer("cluster_w", torch.ones(int(pcfg.get("cluster_k", 8))), persistent=False)
        if cdir:
            freq = torch.tensor(np.load(os.path.join(cdir, f"cluster_freq_k{int(pcfg.get('cluster_k', 8))}.npy")), dtype=torch.float32)
            w = (1.0 / freq.clamp_min(1e-4)) ** self.cluster_gamma
            self.cluster_w = (w / (w * freq).sum()).clone()  # mean weight over the data = 1
        if self.jepa_weight > 0:
            C = self.backbone.n_feature_maps
            h = int(pcfg.get("jepa_hidden", 96))  # bottleneck: full-width convs at full resolution were far too slow
            self.jepa_predictor = nn.Sequential(
                nn.Conv2d(C, h, 1), nn.BatchNorm2d(h), nn.ReLU(),
                nn.Conv2d(h, h, 3, padding=2, dilation=2), nn.BatchNorm2d(h), nn.ReLU(),
                nn.Conv2d(h, h, 3, padding=4, dilation=4), nn.BatchNorm2d(h), nn.ReLU(),
                nn.Conv2d(h, C, 1),
            )
            self.ema_backbone = copy.deepcopy(self.backbone)
            for p_ in self.ema_backbone.parameters():
                p_.requires_grad_(False)

        # ---- EXPLORATORY: distillation from a frozen DINO teacher (off by default)
        self.distill_weight = float(pcfg.get("distill_weight", 0.0))
        self.distill_mode = str(pcfg.get("distill_mode", "gram"))
        self.distill_grid = int(pcfg.get("distill_grid", 16))
        if self.distill_weight > 0:
            from transformers import AutoModel

            teacher = AutoModel.from_pretrained(str(pcfg.get("distill_model"))).eval()
            for p_ in teacher.parameters():
                p_.requires_grad_(False)
            self.__dict__["teacher"] = teacher  # deliberately NOT a registered module: never saved in checkpoints
            if self.distill_mode == "cos":
                self.distill_head = nn.Conv2d(self.backbone.n_feature_maps, teacher.config.hidden_size, 1)

    def forward(self, view):
        feats = self.backbone(view)
        self.__dict__["_last_backbone_feats"] = feats  # reused by the distillation loss
        return self.projection_head(feats)

    def _valid_mask(self, batch, grid):
        """With pretraining.valid_mask, the dataset also returns the ultrasound-sector mask. Warped by the
        same grid as the views (zeros outside the image), it drops background and warp-padding pixels."""
        if len(batch) < 4:
            return None
        mask = rearrange(batch[3], "B C W H 1 -> B C W H").float()
        return F.grid_sample(mask, grid, mode="nearest", align_corners=True) > 0.5

    def _weight_maps(self, batch, grid):
        """(raw weights in view1 frame, weights warped by the same grid as the features) or (None, None)."""
        if self.cluster_gamma <= 0 or len(batch) < 5:
            return None, None
        cl = rearrange(batch[4], "B C W H 1 -> B C W H").long().clamp(0, self.cluster_w.numel() - 1)
        raw = self.cluster_w[cl[:, 0]].unsqueeze(1)
        return raw, F.grid_sample(raw, grid, mode="bilinear", align_corners=True)

    def _jepa_loss(self, view1, raw_w, batch):
        """Hide random blocks of view1 (centres drawn on rare-cluster pixels), predict the EMA-target features there."""
        B, _, W, H = view1.shape
        if raw_w is None:
            raw_w = torch.ones(B, 1, W, H, device=view1.device)
        if len(batch) >= 4:
            raw_w = raw_w * rearrange(batch[3], "B C W H 1 -> B C W H").float()
        probs = raw_w.reshape(B, -1) + 1e-6
        centres = torch.multinomial(probs, self.jepa_blocks, replacement=True)  # B, nb
        cx, cy = centres // H, centres % H
        xs = torch.arange(W, device=view1.device).view(1, 1, W, 1)
        ys = torch.arange(H, device=view1.device).view(1, 1, 1, H)
        half = max(2, int(self.jepa_block_frac * min(W, H) / 2))
        inside = ((xs - cx.view(B, -1, 1, 1)).abs() <= half) & ((ys - cy.view(B, -1, 1, 1)).abs() <= half)
        M = inside.any(1, keepdim=True)  # B,1,W,H bool
        ctx = view1 * (~M).float()
        pred = self.jepa_predictor(self.backbone(ctx))
        with torch.no_grad():
            tgt = self.ema_backbone(view1)
        cos = 1.0 - F.cosine_similarity(pred, tgt.detach(), dim=1, eps=1e-6)  # B,W,H
        sel = M[:, 0]
        if len(batch) >= 4:
            sel = sel & (rearrange(batch[3], "B C W H 1 -> B C W H")[:, 0] > 0.5)
        return (cos * sel).sum() / sel.sum().clamp_min(1)

    def _distill_loss(self, view, valid):
        """view: the (B,1,W,H) input of the LAST forward call; valid: (B,1,W,H) bool or None."""
        teacher = self.__dict__["teacher"]
        if next(teacher.parameters()).device != view.device:
            teacher.to(view.device)
        g = self.distill_grid
        ps = teacher.config.patch_size
        skip = 1 + int(getattr(teacher.config, "num_register_tokens", 0) or 0)
        with torch.no_grad():
            x = F.interpolate(view.float(), size=(g * ps, g * ps), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
            mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            t = teacher(pixel_values=(x - mean) / std).last_hidden_state[:, skip:]  # B, g*g, Ft
            t = F.normalize(t.float(), dim=2)
            keep = torch.ones(len(view), g * g, device=view.device)
            if valid is not None:
                keep = (F.adaptive_avg_pool2d(valid.float(), g).flatten(1) > 0.5).float()
        s = F.adaptive_avg_pool2d(self.__dict__["_last_backbone_feats"], g)  # B, C, g, g
        if self.distill_mode == "cos":
            s = F.normalize(self.distill_head(s).flatten(2).transpose(1, 2).float(), dim=2)
            return (((1 - (s * t).sum(2)) * keep).sum() / keep.sum().clamp_min(1))
        s = F.normalize(s.flatten(2).transpose(1, 2).float(), dim=2)
        pair = keep.unsqueeze(2) * keep.unsqueeze(1)
        diff = (s @ s.transpose(1, 2) - t @ t.transpose(1, 2)) ** 2
        return (diff * pair).sum() / pair.sum().clamp_min(1)

    def training_step(self, batch, batch_idx):
        view1 = rearrange(batch[0], "B C W H 1 -> B C W H")
        view2 = rearrange(batch[1], "B C W H 1 -> B C W H")
        grid = batch[2].squeeze(1)  # remove channel dim (C=1)

        # Apply spatial transformation to the second view
        view2 = F.grid_sample(
            view2,
            grid,
            mode="bicubic",
            align_corners=True,
        )  # shape: (B, C, W, H)
        if self.cfg.data.camus.get("mask_channel"):  # EXPLORATORY: keep the sector-mask channel binary after the warp
            view2 = torch.cat([view2[:, :-1], (view2[:, -1:] > 0.5).to(view2.dtype)], dim=1)

        # Forward pass on the two views
        dense_features_1 = self(view1)
        dense_features_2 = self(view2)

        # Apply spatial transformation to the first view local feature maps
        dense_features_1 = F.grid_sample(
            dense_features_1,
            grid,
            mode="bicubic",
            align_corners=True,
        )

        raw_w, wmap = self._weight_maps(batch, grid)

        # Compute Barlow Twins loss
        train_loss = losses.barlow_loss(
            dense_features_1,
            dense_features_2,
            self.cfg.pretraining.lambda_barlow,
            self.device,
            valid_mask=self._valid_mask(batch, grid),
            weights=wmap,
        )
        if self.distill_weight > 0:  # uses view2 (already warped) = input of the last forward call
            valid2 = self._valid_mask(batch, grid)
            distill = self._distill_loss(view2, valid2)
            self.log("train_distill", distill, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=self.cfg.data.batch_size_pretraining)
            train_loss = train_loss + self.distill_weight * distill
        if self.jepa_weight > 0:
            jepa = self._jepa_loss(view1, raw_w, batch)
            self.log("train_jepa", jepa, on_step=False, on_epoch=True, sync_dist=True, batch_size=self.cfg.data.batch_size_pretraining)
            train_loss = train_loss + self.jepa_weight * jepa

        self.log(
            "train_loss",
            train_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=self.cfg.data.batch_size_pretraining,
        )
        return train_loss

    def validation_step(self, batch, batch_idx):
        view1 = rearrange(batch[0], "B C W H 1 -> B C W H")
        view2 = rearrange(batch[1], "B C W H 1 -> B C W H")
        grid = batch[2].squeeze(1)  # remove channel dim (C=1)

        # Apply spatial transformation to the second view
        view2 = F.grid_sample(
            view2,
            grid,
            mode="bicubic",
            align_corners=True,
        )  # shape: (B, C, W, H)
        if self.cfg.data.camus.get("mask_channel"):  # EXPLORATORY: keep the sector-mask channel binary after the warp
            view2 = torch.cat([view2[:, :-1], (view2[:, -1:] > 0.5).to(view2.dtype)], dim=1)

        # Forward pass on the two views
        dense_features_1 = self(view1)
        dense_features_2 = self(view2)

        # Apply spatial transformation to the first view local feature maps
        dense_features_1 = F.grid_sample(
            dense_features_1,
            grid,
            mode="bicubic",
            align_corners=True,
        )

        raw_w, wmap = self._weight_maps(batch, grid)

        # Compute Barlow Twins loss
        val_loss = losses.barlow_loss(
            dense_features_1,
            dense_features_2,
            self.cfg.pretraining.lambda_barlow,
            self.device,
            valid_mask=self._valid_mask(batch, grid),
            weights=wmap,
        )

        self.log(
            "val_loss",
            val_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=self.cfg.data.batch_size_pretraining,
        )
        return val_loss

    # ---- EXPLORATORY (off by default): keep the conv weights that feed a BatchNorm at their *initial* RMS ----
    # Enabled only with env P2R_NORM_PROJECT=1. BN makes these layers scale-invariant, so projecting the weights back to
    # the init norm after every step leaves the function unchanged but keeps lr/||w||^2 (the effective lr) constant.
    def _norm_targets(self):
        if getattr(self, "_nt", None) is None:
            self._nt = {
                k: v.detach().float().pow(2).mean().sqrt().item() * float(os.environ.get("P2R_NORM_MULT", "1"))
                for k, v in self.backbone.state_dict().items()
                if v.ndim == 4 and (k.endswith("double_conv.0.weight") or k.endswith("double_conv.3.weight"))
            }
        return self._nt

    def on_fit_start(self):
        if os.environ.get("P2R_NORM_PROJECT") == "1":
            self._norm_targets()  # record the init RMS before any update

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.jepa_weight > 0:
            with torch.no_grad():
                for pe, po in zip(self.ema_backbone.parameters(), self.backbone.parameters()):
                    pe.mul_(self.jepa_ema).add_(po.detach(), alpha=1 - self.jepa_ema)
                for be, bo in zip(self.ema_backbone.buffers(), self.backbone.buffers()):
                    be.copy_(bo)
        if os.environ.get("P2R_NORM_PROJECT") != "1":
            return
        with torch.no_grad():
            sd = dict(self.backbone.named_parameters())
            for k, tgt in self._norm_targets().items():
                w = sd[k]
                w.mul_(tgt / w.float().pow(2).mean().sqrt().clamp_min(1e-12))

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            [
                {"params": self.backbone.parameters()},
                {"params": self.projection_head.parameters()},
            ],
            lr=self.cfg.pretraining.lr_backbone,
        )

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(0.05 * total_steps)  # warmup for 5% of total steps

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-6,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        cosine_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-8,
        )

        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine_schedule],
            milestones=[warmup_steps],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
