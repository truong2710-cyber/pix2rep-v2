"""EXPLORATORY: screen external foundation models as possible teachers. Same protocol as explore_fusion_probe
(linear heads = BatchNorm + 1x1 conv, 600 iterations, same labelled patients), three heads side by side:
pix = Pix2Rep backbone only, teacher = frozen external model only, both = concatenation.

External models get UPRIGHT images (our arrays are width-first, i.e. rotated) unless --sideways. Every image is placed
on a fixed square canvas so that training patches and full test images are seen at the same scale.

CAMUS contamination: sam2 / sam3 (natural images), echojepa (MIMIC-IV-Echo), echocare (authors state CAMUS was excluded from
pretraining), dino3 (natural images).

usage: python -m scripts.cardiac.experiments.explore_screen --teacher echocare --pct 1 --seed 42
"""
import argparse, glob, json, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import monai.losses
import monai.metrics
from einops import rearrange
from lightning import seed_everything
from loguru import logger

from pix2repv2.data import camus
from pix2repv2.data.acdc import build_patch_loader
from pix2repv2.data.camus import CAMUSPatchSupervised, CAMUSSupervisedEval
from pix2repv2.finetuning_module import Pix2Repv2FinetuningModule
from pix2repv2.utils import utils
from pix2repv2.utils.utils import Config

CANVAS = 448  # data pixels; the largest test image side is 445
CAP = ["pretraining.backbone.params.max_channels=512", "pretraining.backbone.params.out_channels_repr=512"]
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_teacher(name, device):
    """Returns (model input side, normalise?, fn(x: 1,3,S,S) -> list of (1,c,g,g) maps covering the canvas)."""
    if name == "dino3":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m").eval().to(device)
        skip = 1 + int(getattr(m.config, "num_register_tokens", 0) or 0)

        def run(x):
            t = m(pixel_values=x).last_hidden_state[:, skip:]
            g = x.shape[-1] // 16
            return [rearrange(t, "b (h w) c -> b c h w", h=g)]
        return 896, True, run
    if name == "sam2":
        from transformers import Sam2Model
        m = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").eval().to(device)
        return 1024, True, lambda x: m.get_image_embeddings(x)
    if name == "sam3":
        from transformers import Sam3Model
        m = Sam3Model.from_pretrained("facebook/sam3").vision_encoder.eval().to(device)
        # input is [0,1]; SAM3 normalises with mean 0.5 / std 0.5. Three finest FPN levels, as for SAM2.
        return 1008, False, lambda x: m((x - 0.5) / 0.5).fpn_hidden_states[:3]
    if name.startswith("echocare"):  # echocare = all 5 stages, echocare_s34 = the two deepest only
        from monai.networks.nets.swin_unetr import SwinTransformer
        m = SwinTransformer(in_chans=3, embed_dim=128, window_size=(8, 8), patch_size=(2, 2), depths=(2, 2, 18, 2),
                            num_heads=(4, 8, 16, 32), mlp_ratio=4.0, qkv_bias=True, spatial_dims=2, use_v2=True)
        path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--CAIR-HKISI--EchoCare/snapshots/*/model.safetensors"))[0]
        sd = torch.load(path, map_location="cpu", weights_only=True)  # a torch zip despite the file name
        res = m.load_state_dict(sd, strict=False)
        logger.info(f"echocare: missing {len(res.missing_keys)} {res.missing_keys[:4]} unexpected {len(res.unexpected_keys)} {res.unexpected_keys[:4]}")
        assert not res.missing_keys, "EchoCare weights did not load"
        m.eval().to(device)
        first = 3 if name.endswith("s34") else 0
        return 448, False, lambda x: m(x, normalize=True)[first:]
    if name.startswith("echojepa"):  # echojepa = image path; echojepa_video[224] = repeated frame through the video path
        sys.path.append(os.path.abspath("models_ext/vjepa2_code"))
        from app.vjepa_2_1.models import vision_transformer as vt
        m = vt.vit_base(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_rope=True,
                        img_temporal_dim_size=1, interpolate_rope=True)
        ck = torch.load("models_ext/echojepa/vjepa2_1_vitb_mimic_pt169_c60.pt", map_location="cpu", weights_only=True, mmap=True)
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ck["target_encoder"].items()}
        res = m.load_state_dict(sd, strict=False)
        logger.info(f"echojepa: missing {len(res.missing_keys)} {res.missing_keys[:4]} unexpected {len(res.unexpected_keys)} {res.unexpected_keys[:4]}")
        assert not res.missing_keys, "EchoJEPA weights did not load"
        m.out_layers = [2, 5, 8, 11]
        m.eval().to(device)

        def run(x):
            g = x.shape[-1] // 16
            v = x.unsqueeze(2)
            if "video" in name:
                v = v.repeat(1, 1, 2, 1, 1)  # one tubelet of 2 identical frames -> one temporal token
            return [rearrange(t, "b (h w) c -> b c h w", h=g) for t in m(v)]
        return (224 if name.endswith("224") else 448), True, run
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, choices=["dino3", "sam2", "echocare", "echojepa", "echojepa_video", "echojepa_video224", "echocare_s34", "sam3"])
    ap.add_argument("--backbone", default="pretrain_CAMUS_fovfull_cap512mask")
    ap.add_argument("--pct", type=float, default=1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iters", type=int, default=600); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--sideways", action="store_true")
    ap.add_argument("--out", default="output/explore_screen")
    ap.add_argument("--fullframe", action="store_true", help="train the heads on augmented FULL labelled frames")
    ap.add_argument("--full_iters", type=int, default=400); ap.add_argument("--full_images", type=int, default=4)
    ap.add_argument("--full_pixels", type=int, default=8192)
    ap.add_argument("--overrides", nargs="*", default=[], help="extra config overrides, e.g. data.camus.fill_outside=true")
    ap.add_argument("--name", default=None, help="output tag (default: teacher name); use to keep backbones apart")
    a = ap.parse_args()
    if a.fullframe:
        a.out, a.iters = a.out.rstrip("/") + "_full", a.full_iters
    tag = (a.name or a.teacher) + ("_sideways" if a.sideways else "")
    fn = f"{a.out}/{tag}_{a.pct:g}pct_seed{a.seed}.json"
    if os.path.exists(fn):
        logger.info(f"{fn} exists, skipping"); return
    cfg = Config(overrides=[f"finetuning.num_patients={a.pct:g}", f"data.random_seed={a.seed}"] + CAP + list(a.overrides)).cfg
    seed_everything(a.seed)
    device = torch.device("cuda")
    path = f"output/lightning_logs/pretraining/cardiac/{a.backbone}/checkpoints/best.ckpt"
    backbone = Pix2Repv2FinetuningModule.load_from_checkpoint(path, cfg=cfg, strict=False).backbone.eval().to(device)
    S, norm, run = load_teacher(a.teacher, device)
    for p in backbone.parameters():
        p.requires_grad_(False)
    C = cfg.finetuning.n_classes
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in IMAGENET)

    @torch.no_grad()
    def teacher_lowres(x):  # x: (1,1,W,H) in [0,1] -> (low-res maps over the canvas, image h, w, canvas side)
        img = x if a.sideways else x.transpose(2, 3)
        h, w = img.shape[2:]
        side = max(CANVAS, h, w)
        canvas = F.pad(img, (0, side - w, 0, side - h))
        canvas = F.interpolate(canvas, size=(S, S), mode="bilinear", align_corners=False).expand(1, 3, S, S)
        if norm:
            canvas = (canvas - mean) / std
        return [m.float() for m in run(canvas)], h, w, side

    @torch.no_grad()
    def teacher_rows(maps, w, side, r0, r1):  # features of image rows r0:r1 (teacher orientation) -> (1,F,r1-r0,w)
        ys = (torch.arange(r0, r1, device=device) + 0.5) / side * 2 - 1
        xs = (torch.arange(w, device=device) + 0.5) / side * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None]
        return torch.cat([F.normalize(F.grid_sample(m, grid, mode="bilinear", padding_mode="border",
                                                    align_corners=False), dim=1) for m in maps], 1)

    @torch.no_grad()
    def teacher_map(x):  # (1,1,W,H) -> (1,F,W,H)
        maps, h, w, side = teacher_lowres(x)
        out = teacher_rows(maps, w, side, 0, h)
        return out if a.sideways else out.transpose(2, 3)

    @torch.no_grad()
    def feats(x):
        fp = backbone(x).float()
        ft = torch.cat([teacher_map(x[i:i + 1]) for i in range(len(x))])
        return {"pix": fp, "teacher": ft, "both": torch.cat([fp, ft], 1)}

    @torch.no_grad()
    def test_logits(x, rows=64):  # same as heads[k](feats(x)[k]) but strip by strip (heads are pixel-wise in eval)
        fp = backbone(x).float()
        per_image = []
        for i in range(len(x)):
            maps, h, w, side = teacher_lowres(x[i:i + 1])
            up = fp[i:i + 1] if a.sideways else fp[i:i + 1].transpose(2, 3)
            parts = {k: [] for k in heads}
            for r0 in range(0, h, rows):
                r1 = min(h, r0 + rows)
                ft, p = teacher_rows(maps, w, side, r0, r1), up[:, :, r0:r1]
                for k, f in (("pix", p), ("teacher", ft), ("both", torch.cat([p, ft], 1))):
                    parts[k].append(heads[k](f))
            per_image.append({k: torch.cat(v, 2) for k, v in parts.items()})
        out = {k: torch.cat([d[k] for d in per_image]) for k in heads}
        return out if a.sideways else {k: v.transpose(2, 3) for k, v in out.items()}

    selected = camus.select_nested_patient_ids(cfg)
    ds = CAMUSPatchSupervised(cfg=cfg, is_resampled=True, apply_augmentations=True, apply_elastic_transform=True,
                              selected_patients=selected, split="training")
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=4, drop_last=False)
    heads, opts, scheds = {}, {}, {}
    loss_fn = monai.losses.DiceCELoss(softmax=True, to_onehot_y=True, include_background=False)
    it, t0 = 0, time.time()
    if a.fullframe:
        full = CAMUSSupervisedEval(cfg=cfg, is_resampled=True, split="training", selected_patients=selected)
        cache = []
        for i in range(len(full)):
            img, gt = full[i][0], full[i][1]
            x = rearrange(img, "C W H 1 -> 1 C W H").float().to(device)
            # the ground truth comes at the original resolution: bring it to the image grid
            y = F.interpolate(rearrange(gt, "C W H 1 -> 1 C W H").float(), size=x.shape[2:], mode="nearest").to(device)
            cache.append((x, y))
        logger.info(f"full-frame training on {len(cache)} labelled images")

        def augment(x, y):
            u = lambda lo, hi: float(torch.empty(1).uniform_(lo, hi))
            ang, sc = u(-0.26, 0.26), u(0.85, 1.15)
            W_, H_ = x.shape[2:]  # affine_grid works in normalised coords: keep the rotation isotropic in pixels
            c, sn = torch.cos(torch.tensor(ang)).item() / sc, torch.sin(torch.tensor(ang)).item() / sc
            theta = torch.tensor([[[c, -sn * W_ / H_, u(-0.1, 0.1)], [sn * H_ / W_, c, u(-0.1, 0.1)]]], device=device)
            g = F.affine_grid(theta, list(x.shape), align_corners=False)
            xa = F.grid_sample(x, g, mode="bilinear", align_corners=False)
            ya = F.grid_sample(y, g, mode="nearest", align_corners=False)
            xa = (xa.clamp(0, 1) ** u(0.7, 1.5) * u(0.85, 1.15)).clamp(0, 1)
            return xa, ya.long()

        while it < a.iters:
            xs, ys = {"pix": [], "teacher": [], "both": []}, []
            for j in torch.randint(len(cache), (a.full_images,)).tolist():
                x, y = augment(*cache[j])
                with torch.no_grad():
                    fp, ft = backbone(x).float(), teacher_map(x)
                    idx = torch.randint(y[0, 0].numel(), (a.full_pixels,), device=device)
                    p_, t_ = fp.flatten(2)[:, :, idx], ft.flatten(2)[:, :, idx]
                    del fp, ft
                for k, v in (("pix", p_), ("teacher", t_), ("both", torch.cat([p_, t_], 1))):
                    xs[k].append(v)
                ys.append(y.flatten(2)[:, :, idx])
            f = {k: torch.cat(v, 2).unsqueeze(-1) for k, v in xs.items()}  # (1,F,N,1): sampled pixels as one column
            y = torch.cat(ys, 2).unsqueeze(-1)
            if not heads:
                for k, v in f.items():
                    heads[k] = nn.Sequential(nn.BatchNorm2d(v.shape[1]), nn.Conv2d(v.shape[1], C, 1)).to(device)
                    opts[k] = torch.optim.AdamW(heads[k].parameters(), lr=a.lr, weight_decay=1e-4)
                    scheds[k] = torch.optim.lr_scheduler.CosineAnnealingLR(opts[k], T_max=a.iters)
                logger.info(f"teacher channels {f['teacher'].shape[1]}")
            for k in heads:
                opts[k].zero_grad()
                loss = loss_fn(heads[k](f[k]), y)
                loss.backward(); opts[k].step(); scheds[k].step()
            it += 1
            if it % 50 == 0:
                logger.info(f"iter {it} loss(both) {loss.item():.3f} ({time.time()-t0:.0f}s)")
    while it < a.iters:
        for batch in loader:
            x = rearrange(batch[0], "B C W H 1 -> B C W H").float().to(device)
            y = rearrange(batch[1], "B C W H 1 -> B C W H").long().to(device)
            f = feats(x)
            if not heads:
                for k, v in f.items():
                    heads[k] = nn.Sequential(nn.BatchNorm2d(v.shape[1]), nn.Conv2d(v.shape[1], C, 1)).to(device)
                    opts[k] = torch.optim.AdamW(heads[k].parameters(), lr=a.lr, weight_decay=1e-4)
                    scheds[k] = torch.optim.lr_scheduler.CosineAnnealingLR(opts[k], T_max=a.iters)
                logger.info(f"teacher channels {f['teacher'].shape[1]}")
            for k in heads:
                opts[k].zero_grad()
                loss = loss_fn(heads[k](f[k]), y)
                loss.backward(); opts[k].step(); scheds[k].step()
            it += 1
            if it % 100 == 0:
                logger.info(f"iter {it} loss(both) {loss.item():.3f} ({time.time()-t0:.0f}s)")
            if it >= a.iters:
                break
    for h in heads.values():
        h.eval()
    test = build_patch_loader(CAMUSSupervisedEval(cfg=cfg, is_resampled=True), batch_size=1, shuffle=False)
    dice = {k: monai.metrics.DiceMetric(include_background=False, reduction="mean", num_classes=C) for k in heads}
    pcd = {k: monai.metrics.DiceMetric(include_background=False, reduction="mean_batch", num_classes=C) for k in heads}
    with torch.no_grad():
        for imgs, masks, pid, orig_spacing, actual_spacing_out in test:
            x = rearrange(imgs, "1 C W H D -> D C W H").float().to(device)
            lg = test_logits(x)
            sw, sh, sd = (orig_spacing[j].item() for j in range(3))
            aso = tuple(actual_spacing_out[j].item() for j in range(3))
            m = masks.int().to(device)
            for k, h in heads.items():
                sm = torch.softmax(rearrange(lg[k], "D C W H -> C W H D"), 0)
                sm, _ = utils.resample(sm, spacing_in=aso, spacing_out=(sw, sh, sd), mode="bicubic")
                pred = torch.argmax(sm, 0, keepdim=True).unsqueeze(0)
                dice[k](pred, m); pcd[k](pred, m)
    res = {"teacher_name": tag, "fullframe": a.fullframe, "backbone": a.backbone, "pct": a.pct, "seed": a.seed, "iters": a.iters,
           "overrides": list(a.overrides)}
    for k in heads:
        res[k] = {"mean_dice": float(dice[k].aggregate().item()), "per_class": [float(v) for v in pcd[k].aggregate()]}
        logger.info(f"{k}: mean Dice {res[k]['mean_dice']*100:.1f} per class {[round(v*100,1) for v in res[k]['per_class']]}")
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(fn, "w"), indent=1)
    logger.info(f"saved {fn} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
