import lightning as L
import monai.losses
import monai.metrics
import torch
from einops import rearrange

from pix2repv2.models.layers import OutConv
from pix2repv2.models.registry import build_backbone
from pix2repv2.utils import utils


class Pix2Repv2FinetuningModule(L.LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        flattened_cfg = utils.flatten_finetuning_cfg(cfg)
        self.save_hyperparameters(flattened_cfg)
        self.cfg = cfg

        # Backbone architecture
        self.backbone = build_backbone(self.cfg)
        # EXPLORATORY (temporal input): a 1-channel pretrained first conv is spread over n input channels (weight / n),
        # so that at initialisation the model gives the same output as before when all channels are equal
        def _expand_in_channels(state_dict, prefix, *args):
            own = self.state_dict()
            for k, v in state_dict.items():
                if k in own and v.ndim == 4 and own[k].ndim == 4 and v.shape[1] == 1 and own[k].shape[1] > 1 and v.shape[0] == own[k].shape[0]:
                    state_dict[k] = v.repeat(1, own[k].shape[1], 1, 1) / own[k].shape[1]
        self._register_load_state_dict_pre_hook(_expand_in_channels)

        # Finetuning head
        self.finetuning_layer = OutConv(
            self.backbone.n_feature_maps,
            self.cfg.finetuning.n_classes,
        )

        # EXPLORATORY: optional frozen external-model branch (off by default)
        self.fusion = None
        if self.cfg.finetuning.get("fusion_teacher"):
            from pix2repv2.models.fusion_teacher import build_fusion

            mode = self.cfg.finetuning.get("fusion_mode") or "late"
            channels = None
            if mode == "mid":  # channels of the stride-8 encoder map (output of down3)
                channels = [m for m in self.backbone.down3.modules() if isinstance(m, torch.nn.Conv2d)][-1].out_channels
            self.fusion = build_fusion(self.cfg, self.cfg.finetuning.n_classes, channels=channels)

        # EXPLORATORY plug-and-play modules (pix2repv2/models/plugins.py), all identity at initialisation, off by default
        from pix2repv2.models import plugins as _pl
        C, K = self.backbone.n_feature_maps, self.cfg.finetuning.n_classes
        self.plugin_twin = _pl.FrozenTwin(build_backbone(self.cfg), C) if self.cfg.finetuning.get("plugin_twin") else None
        self.plugin_spr = _pl.SelfPrototypeRefinement(K) if self.cfg.finetuning.get("plugin_spr") else None
        self.plugin_fap = _pl.FeatureAffinityPropagation(C, K) if self.cfg.finetuning.get("plugin_fap") else None
        m_imp = int(self.cfg.finetuning.get("plugin_imprint") or 0)
        self.plugin_imprint = _pl.ImprintedPrototypeHead(C, K, m_imp) if m_imp > 0 else None
        # EXPLORATORY plug-in (finetuning.plugin_sdf=lambda): auxiliary 1x1 head regressing each foreground class's
        # signed distance map (tanh(d / plugin_sdf_tau px), negative inside) from the backbone features; training-only
        # extra supervision on the same labels (boundary geometry), not used at inference
        self.plugin_sdf = torch.nn.Conv2d(C, K - 1, 1) if float(self.cfg.finetuning.get("plugin_sdf") or 0) > 0 else None

        # Fine-tuning loss (for DiceLoss only, set lambda_ce=0.0 in config)
        self.dice_ce_loss = monai.losses.DiceCELoss(
            include_background=False,
            to_onehot_y=True,
            reduction="mean",
            softmax=True,  # only used by the `DiceLoss` component
            lambda_dice=self.cfg.finetuning.lambda_dice,
            lambda_ce=self.cfg.finetuning.lambda_ce,
        )
        # Dice metric for validation
        self.dice = monai.metrics.DiceMetric(
            include_background=False,
            reduction="mean",
            num_classes=self.cfg.finetuning.n_classes,
        )

    def _fusion_drop(self, x: torch.Tensor) -> torch.Tensor:
        """Training only: drop the DINOv3 contribution for a random subset of the images (finetuning.fusion_drop_p)."""
        p = float(self.cfg.finetuning.get("fusion_drop_p") or 0.0)
        if not self.training or p <= 0:
            return x
        keep = (torch.rand(len(x), 1, 1, 1, device=x.device) >= p).to(x.dtype)
        return x * keep

    def _backbone_mid(self, images: torch.Tensor, context) -> torch.Tensor:
        """U-Net forward (same layers as UNet.forward) with DINOv3 features added at stride 8, before down4."""
        b = self.backbone
        x1 = b.inc(images)
        x2 = b.down1(x1)
        x3 = b.down2(x2)
        x4 = b.down3(x3)
        x4 = x4 + self._fusion_drop(self.fusion.inject(*context).to(x4.dtype))
        x5 = b.down4(x4)
        x6 = b.down5(x5)
        x = b.up1(x6, x5)
        x = b.up2(x, x4)
        x = b.up3(x, x3)
        x = b.up4(x, x2)
        return b.up5(x, x1)

    def forward(self, images: torch.Tensor, context=None) -> torch.Tensor:
        if self.fusion is not None and self.fusion.mode == "mid":
            context = context if context is not None else self.fusion.whole(images)
            return self.finetuning_layer(self._backbone_mid(images, context))
        features = self.backbone(images)
        self._last_feats = features if self.plugin_sdf is not None else None
        if self.plugin_twin is not None:
            features = self.plugin_twin(images, features)
        logits = self.finetuning_layer(features) if self.plugin_imprint is None else self.plugin_imprint(features)
        if self.plugin_spr is not None:
            logits = self.plugin_spr(features, logits)
        if self.plugin_fap is not None:
            logits = self.plugin_fap(features, logits)
        if self.fusion is not None:
            logits = logits + self._fusion_drop(self.fusion(images) if context is None else self.fusion.forward_context(*context))
        return logits  # shape: (B, num_classes, H, W)

    def training_step(self, batch, batch_idx):
        images = rearrange(batch[0], "B C W H 1 -> B C W H")
        masks = rearrange(batch[1], "B C W H 1 -> B C W H")
        sched = self.cfg.finetuning.get("patch_schedule")
        if sched:  # EXPLORATORY curriculum: centre-crop the (largest-size) patches to this epoch's size, e.g. "128x160x192x224x256"
            sizes = [int(v) for v in str(sched).split("x")]
            p = sizes[min(len(sizes) - 1, self.current_epoch * len(sizes) // int(self.cfg.finetuning.num_epochs))]
            i0, j0 = (images.shape[-2] - p) // 2, (images.shape[-1] - p) // 2
            images, masks = images[..., i0:i0 + p, j0:j0 + p], masks[..., i0:i0 + p, j0:j0 + p]
        logits = self(images, tuple(batch[4:6]) if len(batch) > 4 else None)
        m = int(self.cfg.finetuning.get("loss_margin") or 0)
        if m > 0:  # EXPLORATORY: supervise only the central pixels (full context); the crop border is input only
            logits, masks = logits[..., m:-m, m:-m], masks[..., m:-m, m:-m]
        train_loss = self.dice_ce_loss(logits, masks)
        if self.plugin_sdf is not None:
            train_loss = train_loss + float(self.cfg.finetuning.plugin_sdf) * self._sdf_loss(self._last_feats, masks, m)
        a_sp = float(self.cfg.finetuning.get("l2sp") or 0)
        if a_sp > 0:  # EXPLORATORY L2-SP: pull the backbone toward its starting (pretrained, rescaled) weights
            if not hasattr(self, "_w0"):
                self._w0 = {n: q.detach().clone() for n, q in self.backbone.named_parameters()}
            pen = sum(((q - self._w0[n]) ** 2).sum() for n, q in self.backbone.named_parameters())
            self.log("l2sp_pen", pen, on_step=True, on_epoch=True, batch_size=self.cfg.data.batch_size_finetuning)
            train_loss = train_loss + a_sp * pen
        self.log(
            "train_loss",
            train_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.cfg.data.batch_size_finetuning,
        )

        return train_loss

    def _sdf_loss(self, feats, masks, m=0):
        """EXPLORATORY: L1 between tanh(predicted SDF) and tanh(true SDF / tau) per foreground class."""
        from scipy.ndimage import distance_transform_edt as edt
        import numpy as np
        tau = float(self.cfg.finetuning.get("plugin_sdf_tau") or 20.0)
        y = masks[:, 0].detach().cpu().numpy().astype(np.int64)  # (B, W, H)
        K = self.cfg.finetuning.n_classes
        tgt = np.zeros((y.shape[0], K - 1) + y.shape[1:], dtype=np.float32)
        for b in range(y.shape[0]):
            for k in range(1, K):
                fg = y[b] == k
                if fg.any() and (~fg).any():
                    tgt[b, k - 1] = edt(~fg) - edt(fg)  # > 0 outside, < 0 inside
                else:
                    tgt[b, k - 1] = (1.0 if not fg.any() else -1.0) * tau * 3
        tgt = torch.tanh(torch.from_numpy(tgt).to(feats.device) / tau)
        pred = torch.tanh(self.plugin_sdf(feats))
        if m > 0:
            pred = pred[..., m:-m, m:-m]
        loss = (pred - tgt).abs().mean()
        self.log("sdf_loss", loss, on_step=True, on_epoch=True, batch_size=self.cfg.data.batch_size_finetuning)
        return loss

    def validation_step(self, batch, batch_idx):
        images = rearrange(batch[0], "B C W H 1 -> B C W H")
        masks = rearrange(batch[1], "B C W H 1 -> B C W H")
        logits = self(images, tuple(batch[4:6]) if len(batch) > 4 else None)
        val_loss = self.dice_ce_loss(logits, masks)
        self.log(
            "val_loss",
            val_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.cfg.data.batch_size_finetuning,
        )

        # Computing Dice score for the current batch (to be aggregated at epoch end)
        softmax = torch.nn.Softmax(dim=1)
        preds_labels = torch.argmax(softmax(logits), dim=1, keepdim=True)
        self.dice(preds_labels, masks)

        return val_loss

    def on_validation_epoch_end(self):
        # NOTE: .aggregate() returns a tensor of per-class Dice scores averaged across all batches
        # (only apply reduction on `not-NaN` values)
        val_dice_scores = self.dice.aggregate().item()
        self.log("val_dice", val_dice_scores)
        self.dice.reset()

    # EXPLORATORY (finetuning.ema_decay > 0): exponential moving average of all trainable weights; validation, the
    # checkpoints (best.ckpt -> test) use the EMA weights, training continues on the raw weights.
    def _ema_d(self):
        return float(self.cfg.finetuning.get("ema_decay") or 0)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        d = self._ema_d()
        if d <= 0:
            return
        with torch.no_grad():
            ps = dict(self.named_parameters())
            if not hasattr(self, "_ema"):
                self._ema = {n: p.detach().clone() for n, p in ps.items()}
            else:
                for n, p in ps.items():
                    self._ema[n].mul_(d).add_(p.detach(), alpha=1 - d)

    def on_validation_epoch_start(self):
        if self._ema_d() > 0 and hasattr(self, "_ema") and not getattr(self, "_swapped", False):
            with torch.no_grad():
                ps = dict(self.named_parameters())
                self._raw = {n: p.detach().clone() for n, p in ps.items()}
                for n, p in ps.items():
                    p.copy_(self._ema[n])
            self._swapped = True

    def _ema_restore(self):
        if getattr(self, "_swapped", False):
            with torch.no_grad():
                for n, p in self.named_parameters():
                    p.copy_(self._raw[n])
            self._swapped = False

    def on_fit_start(self):
        # EXPLORATORY FrozenTwin: copy the (pretrained, already loaded) backbone into the frozen twin once
        if self.plugin_twin is not None and not self.plugin_twin.initialised:
            self.plugin_twin.twin.load_state_dict(self.backbone.state_dict())
            self.plugin_twin.initialised = True

    def on_train_start(self):
        # EXPLORATORY imprinted head: k-means prototypes per class from the labelled training patches (pretrained
        # backbone, eval-mode BN, 4 passes over the augmented training loader, <= 4000 pixels per class per pass)
        if self.plugin_imprint is None or int(self.plugin_imprint.imprinted) == 1:
            return
        was = self.backbone.training
        self.backbone.eval()
        bank = [[] for _ in range(self.cfg.finetuning.n_classes)]
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for _ in range(4):
                for batch in self.trainer.train_dataloader:
                    x = rearrange(batch[0], "B C W H 1 -> B C W H").to(self.device)
                    y = rearrange(batch[1], "B C W H 1 -> B C W H").to(self.device)[:, 0]
                    f = torch.nn.functional.normalize(self.backbone(x), dim=1).permute(0, 2, 3, 1)  # (B, W, H, C)
                    for k in range(len(bank)):
                        fk = f[y == k]
                        if len(fk):
                            bank[k].append(fk[torch.randperm(len(fk), generator=g)[:4000].to(fk.device)].cpu())
        self.plugin_imprint.imprint([torch.cat(b) for b in bank])
        self.backbone.train(was)

    def on_train_epoch_end(self):
        self._ema_restore()

    def on_train_epoch_start(self):
        self._ema_restore()
        if self.cfg.finetuning.get("bn_frozen"):  # EXPLORATORY: backbone BatchNorm in eval mode (pretrained running stats, no batch stats)
            for m in self.backbone.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        # EXPLORATORY (LP-FT): train only the segmentation head for the first `lp_epochs` epochs (backbone frozen,
        # batch-norm statistics frozen too), then the whole network. Off (0) by default.
        lp = int(self.cfg.finetuning.get("lp_epochs") or 0)
        if lp:
            frozen = self.current_epoch < lp
            for p in self.backbone.parameters():
                p.requires_grad = not frozen
            if frozen:
                self.backbone.eval()

    def configure_optimizers(self):
        # Different LRs for backbone and segmentation head
        lr_dec = self.cfg.finetuning.get("lr_decoder")  # EXPLORATORY: own LR for the U-Net decoder (up* blocks)
        if lr_dec is None:
            bb_groups = [{"params": self.backbone.parameters(), "lr": self.cfg.finetuning.finetuning_lr_backbone}]
        else:
            dec = [p for n, p in self.backbone.named_parameters() if n.startswith("up")]
            enc = [p for n, p in self.backbone.named_parameters() if not n.startswith("up")]
            bb_groups = [{"params": enc, "lr": self.cfg.finetuning.finetuning_lr_backbone},
                         {"params": dec, "lr": float(lr_dec)}]
        param_groups = bb_groups + [
            {
                "params": self.finetuning_layer.parameters(),
                "lr": self.cfg.finetuning.finetuning_lr_outconv,
            },
        ]

        plug = [p for m in (self.plugin_twin, self.plugin_spr, self.plugin_fap, self.plugin_imprint, self.plugin_sdf) if m is not None for p in m.parameters() if p.requires_grad]
        if plug:  # EXPLORATORY plug-in modules: trained at the head learning rate
            param_groups.append({"params": plug, "lr": float(self.cfg.finetuning.get("plugin_lr") or self.cfg.finetuning.finetuning_lr_outconv)})
        if self.fusion is not None:
            param_groups.append(
                {
                    "params": self.fusion.parameters(),
                    "lr": self.cfg.finetuning.get("fusion_lr") or self.cfg.finetuning.finetuning_lr_outconv,
                }
            )

        wd = self.cfg.finetuning.get("weight_decay")  # EXPLORATORY: AdamW weight decay (None = torch default 0.01)
        optimizer = torch.optim.AdamW(param_groups) if wd is None else torch.optim.AdamW(param_groups, weight_decay=float(wd))
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(0.03 * total_steps)  # 3% warmup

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
