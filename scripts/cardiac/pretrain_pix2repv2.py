import argparse
import os

import torch
import wandb_osh
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from loguru import logger
from torch.utils.data import ConcatDataset
from wandb_osh.lightning_hooks import TriggerWandbSyncLightningCallback

from pix2repv2.data.acdc import (
    ACDCPatchSSL,
    build_patch_loader,
    create_train_val_subsets,
)
from pix2repv2.data.camus import CAMUSPatchSSL
from pix2repv2.data.mnms import MnMsPatchSSL
from pix2repv2.data.mnms2 import MnMs2PatchSSL
from pix2repv2.pretraining_module import Pix2Repv2PretrainingModule
from pix2repv2.utils.utils import Config, ModelCheckpointSymlink, wandb_run_meta

wandb_osh.set_log_level("ERROR")


def main(
    cfg: dict,
    train_loader_ssl: torch.utils.data.DataLoader,
    val_loader_ssl: torch.utils.data.DataLoader,
    experiment_name: str,
    distributed: bool,
    resume: bool = False,
    wandb_id: str | None = None,
    dataset: str = "ACDC",
    early_stopping_patience: int = 0,
):
    meta = wandb_run_meta(dataset=dataset, stage="pretrain", exp_name=experiment_name)
    wandb_kwargs = {}
    if wandb_id is not None:
        # Continue logging into an existing WandB run (same curves) instead of creating a new one
        wandb_kwargs = {"id": wandb_id, "resume": "allow"}
    wandb_logger = WandbLogger(
        project="Pix2Repv2-pretraining",
        name=meta["name"],
        group=meta["group"],
        tags=meta["tags"],
        save_dir="output",
        **wandb_kwargs,
    )
    wandb_logger.experiment.config.update(meta["config"], allow_val_change=True)

    last_ckpt_callback = ModelCheckpoint(
        dirpath=f"output/lightning_logs/pretraining/cardiac/{experiment_name}/checkpoints/",
        save_last="link",  # create a symlink to the last checkpoint
        save_top_k=0,  # save full last checkpoint to resume training if needed
        monitor=None,
    )

    best_ckpt_callback = ModelCheckpointSymlink(
        dirpath=f"output/lightning_logs/pretraining/cardiac/{experiment_name}/checkpoints/",
        save_top_k=3,
        save_weights_only=True,  # for intermediate checkpoints, only saving weights
        monitor="val_loss",
        mode="min",
    )

    if distributed:
        logger.info("Distributed training: enabled")
        strategy = "ddp"
        devices = 4
        num_nodes = 2

        # Syncing BatchNorm only for BT loss (+ projection head). Otherwise, overhead is probably not worth it.
        if (
            hasattr(cfg.pretraining.backbone.params, "norm")
            and cfg.pretraining.backbone.params.norm != "batch"
        ):
            sync_batchnorm = True
        else:
            sync_batchnorm = False

    else:
        logger.info("Distributed training: disabled")
        strategy = "auto"
        devices = 1
        num_nodes = 1
        sync_batchnorm = False

    model = Pix2Repv2PretrainingModule(cfg)
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        TriggerWandbSyncLightningCallback(),
        last_ckpt_callback,
        best_ckpt_callback,
    ]
    if early_stopping_patience > 0:
        # stop when val_loss has not improved for `early_stopping_patience` validation epochs
        callbacks.append(
            EarlyStopping(monitor="val_loss", mode="min", patience=early_stopping_patience)
        )
    trainer = Trainer(
        accelerator="cuda",
        strategy=strategy,
        devices=devices,
        num_nodes=num_nodes,
        deterministic="warn",  # use deterministic algorithms whenever possible
        logger=wandb_logger,
        max_epochs=cfg.pretraining.num_epochs,
        sync_batchnorm=sync_batchnorm,
        callbacks=callbacks,
    )
    ckpt_path = None
    if resume:
        # Full checkpoint (weights + optimizer + LR scheduler + epoch/step counters) written at the
        # end of every epoch. Resuming requires the same batch size and num_epochs as the original
        # run, since the LR schedule is computed from the total number of steps.
        ckpt_path = f"output/lightning_logs/pretraining/cardiac/{experiment_name}/checkpoints/last.ckpt"
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"--resume given but no checkpoint found at {ckpt_path}")
        logger.info(f"Resuming pretraining from {ckpt_path}")

    trainer.fit(model, train_loader_ssl, val_loader_ssl, ckpt_path=ckpt_path)

    if num_nodes > 1:
        if trainer.strategy.launcher is not None:
            # NOTE: This forces all ranks (including those on other nodes)
            # to wait until the master node finished the checkpointing symlinks (avoid sync errors).
            trainer.strategy.barrier("end_of_training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretraining_dataset",
        type=str,
        default="ACDC",
        help="Which dataset(s) to use for pretraining. Could be ACDC, MnMs, MnMs2, all (cardiac MRI) or CAMUS (echocardiography)",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        help="Experiment name for WandB tracking and checkpoint saving",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",  # Sets the value to True if the flag is present
        default=False,  # Sets the value to False if the flag is absent
        help="Whether to use distributed training (DDP)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from output/lightning_logs/pretraining/cardiac/<exp_name>/checkpoints/last.ckpt "
        "(use the same --overrides, e.g. batch size, as the original run)",
    )
    parser.add_argument(
        "--wandb_id",
        type=str,
        default=None,
        help="ID of an existing WandB run to keep logging into (e.g. when resuming)",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=0,
        help="If > 0, stop when val_loss has not improved for this many epochs (0 = disabled)",
    )
    parser.add_argument("--overrides", nargs="*", default=[])
    args = parser.parse_args()
    assert args.exp_name is not None, "Each experience should have a name!"

    cfg = Config(overrides=args.overrides).cfg
    seed_everything(cfg.data.random_seed, workers=True)

    if args.pretraining_dataset == "ACDC":
        acdc_ssl_patch_ds = ACDCPatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
        )
        # NOTE: ACDC doesn't have a predefined validation set. We create a validation set
        # by splitting the training set at the slice level (10% of total slices go to validation).
        train_subset, val_subset = create_train_val_subsets(
            patch_dataset=acdc_ssl_patch_ds,
            cfg=cfg,
        )
        logger.info("ACDC dataloaders construction")
        train_loader_ssl = build_patch_loader(
            patch_dataset=train_subset,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=True,
        )
        val_loader_ssl = build_patch_loader(
            patch_dataset=val_subset,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=False,
        )

    elif args.pretraining_dataset == "MnMs":
        mnms_ssl_patch_ds = MnMsPatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
            split="training",
        )
        val_mnms_ssl_patch_ds = MnMsPatchSSL(
            cfg=cfg,
            apply_augmentations=False,
            apply_elastic_transform=False,
            split="validation",
        )
        logger.info("MnMs dataloaders construction")
        train_loader_ssl = build_patch_loader(
            patch_dataset=mnms_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=True,
        )
        val_loader_ssl = build_patch_loader(
            patch_dataset=val_mnms_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=False,
        )

    elif args.pretraining_dataset == "MnMs2":
        mnms2_ssl_patch_ds = MnMs2PatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
            split="training",
        )
        val_mnms2_ssl_patch_ds = MnMs2PatchSSL(
            cfg=cfg,
            apply_augmentations=False,
            apply_elastic_transform=False,
            split="validation",
        )
        logger.info("MnMs2 dataloaders construction")
        train_loader_ssl = build_patch_loader(
            patch_dataset=mnms2_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=True,
        )
        val_loader_ssl = build_patch_loader(
            patch_dataset=val_mnms2_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=False,
        )

    elif args.pretraining_dataset == "CAMUS":
        # CAMUS has an official train/val/test split: pretrain on all half-sequence frames of
        # the training patients, validate on the validation patients (test patients unseen).
        camus_ssl_patch_ds = CAMUSPatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
            split="training",
        )
        val_camus_ssl_patch_ds = CAMUSPatchSSL(
            cfg=cfg,
            apply_augmentations=False,
            apply_elastic_transform=False,
            split="validation",
        )
        mix = float(cfg.data.camus.get("joint_acdc_ssl") or 0)
        if mix > 0:
            # EXPLORATORY (joint multi-modality pretraining): every epoch also draws mix x len(CAMUS) random ACDC
            # (cine-MRI) SSL patches with the ACDC default crop range; ACDC val subset added to validation.
            # The valid-pixel mask (pretraining.valid_mask) is all ones for ACDC.
            import numpy as _np
            base = Config(overrides=[]).cfg.pretraining
            acdc_all = ACDCPatchSSL(cfg=cfg, apply_augmentations=True, apply_elastic_transform=True,
                                    min_patch_size_factor=base.min_patch_size_factor,
                                    max_patch_size_factor=base.max_patch_size_factor)
            acdc_tr, acdc_va = create_train_val_subsets(patch_dataset=acdc_all, cfg=cfg)
            with_mask = bool(cfg.pretraining.get("valid_mask", False))

            class _Mix(torch.utils.data.Dataset):
                def __init__(self, cam, acd, n_extra, rand):
                    self.cam, self.acd, self.n_extra, self.rand = cam, acd, n_extra, rand

                def __len__(self):
                    return len(self.cam) + self.n_extra

                def __getitem__(self, i):
                    if i < len(self.cam):
                        return self.cam[i]
                    j = int(_np.random.randint(len(self.acd))) if self.rand else (i - len(self.cam)) % len(self.acd)
                    it = self.acd[j]
                    if with_mask:
                        it = tuple(it) + (torch.ones_like(it[0], dtype=torch.int32),)
                    return it

            camus_ssl_patch_ds = _Mix(camus_ssl_patch_ds, acdc_tr, int(mix * len(camus_ssl_patch_ds)), True)
            val_camus_ssl_patch_ds = _Mix(val_camus_ssl_patch_ds, acdc_va, min(len(acdc_va), int(mix * len(val_camus_ssl_patch_ds))), False)
            logger.info(f"joint SSL: {len(camus_ssl_patch_ds)} train items ({camus_ssl_patch_ds.n_extra} ACDC), {len(val_camus_ssl_patch_ds)} val items")
        logger.info("CAMUS dataloaders construction")
        train_loader_ssl = build_patch_loader(
            patch_dataset=camus_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=True,
        )
        val_loader_ssl = build_patch_loader(
            patch_dataset=val_camus_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=False,
        )

    elif args.pretraining_dataset == "all":
        acdc_patch_ds = ACDCPatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
        )
        train_acdc_patch_subset, val_acdc_patch_subset = create_train_val_subsets(
            patch_dataset=acdc_patch_ds,
            cfg=cfg,
        )
        train_mnms_patch_ds = MnMsPatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
            split="training",
        )
        train_mnms2_patch_ds = MnMs2PatchSSL(
            cfg=cfg,
            apply_augmentations=True,
            apply_elastic_transform=True,
            split="training",
        )
        train_ssl_patch_ds = ConcatDataset(
            datasets=[
                train_acdc_patch_subset,
                train_mnms_patch_ds,
                train_mnms2_patch_ds,
            ],
        )

        val_mnms_patch_ds = MnMsPatchSSL(
            cfg=cfg,
            apply_augmentations=False,
            apply_elastic_transform=False,
            split="validation",
        )
        val_mnms2_patch_ds = MnMs2PatchSSL(
            cfg=cfg,
            apply_augmentations=False,
            apply_elastic_transform=False,
            split="validation",
        )
        val_ssl_patch_ds = ConcatDataset(
            datasets=[val_acdc_patch_subset, val_mnms_patch_ds, val_mnms2_patch_ds],
        )

        logger.info("ACDC + MnMs + MnMs2 dataloaders construction")
        train_loader_ssl = build_patch_loader(
            train_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=True,
        )
        val_loader_ssl = build_patch_loader(
            val_ssl_patch_ds,
            batch_size=cfg.data.batch_size_pretraining,
            shuffle=False,
        )

    else:
        raise ValueError(
            f"Unknown dataset(s) for pretraining: {args.pretraining_dataset}. "
            f"Should be ACDC, MnMs, MnMs2, all or CAMUS"
        )

    main(
        cfg=cfg,
        train_loader_ssl=train_loader_ssl,
        val_loader_ssl=val_loader_ssl,
        experiment_name=args.exp_name,
        distributed=args.distributed,
        resume=args.resume,
        wandb_id=args.wandb_id,
        dataset=args.pretraining_dataset,
        early_stopping_patience=args.early_stopping_patience,
    )
