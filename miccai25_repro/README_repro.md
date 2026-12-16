# Re-implementation of "Adapting Vision Foundation Models for Real-time Ultrasound Image Segmentation" (MICCAI 2025)

Paper: Zhang et al., arXiv 2503.24368. Code here is written from the paper text only (the authors' code was not used).

## Files
- `adpseg.py` model: SAM2 Hiera-L (frozen) + bottleneck adapters, frozen DINOv2 ViT-S/14, channel interleaving, hierarchical decoder.
- `train.py` data, augmentation, training, validation-loss model selection, test Dice. One run = one (label %, seed).
- `run_queue.sh`, `tasks.txt` queue of the 9 runs (1/10/100 % labels x seeds 1-3), one worker per GPU.
- `third_party/sam2`, `third_party/dinov2` upstream model code (Meta, Apache-2.0) used only for the pretrained encoders; `weights/` official checkpoints
  (`sam2_hiera_large.pt`, `dinov2_vits14_pretrain.pth`); `stubs/iopath` tiny stub (only needed to import SAM2's Hiera file).
- `results/*.json` per-run metrics (including per-image Dice), `logs/*.log` training logs.

## What follows the paper
- Hiera-L image encoder (SAM2), d_hiera = 256 at the four scales (strides 4/8/16/32), DINOv2 ViT-S/14 (d_dino = 384), both frozen.
- Adapter(X) = GELU(X W_down + b_down) W_up + b_up + X with r = d/4 after every Hiera multi-scale block; only adapters, the DINOv2 projection and
  the decoder train (13.4 M of 248 M parameters).
- DINOv2 features resized bilinearly to each scale, linear projection 384 -> 256, channel interleaving -> 512 channels per scale.
- Hierarchical decoder, channels 256/128/64, transposed-conv upsampling + concatenation + conv block; full-resolution head.
- 224x224 images, MONAI DiceCELoss, Adam, linear warmup 0 -> 1e-4 then cosine decay, 300 epochs, model with the lowest validation loss,
  augmentation (flip, rotation, scaling, contrast, Gaussian noise, smoothing) with probability 0.5.
- Metric: Dice averaged over LV and LA, per image (myocardium merged into background, as the paper only reports LV and LA).

## Choices the paper leaves open (our assumptions)
- adapter at the output of each Hiera block, up-projection zero-initialised; SAM2 FPN neck frozen; one shared DINOv2 projection;
- batch size 8, warmup = 3 % of the steps, rotation +-20 deg, scale 0.8-1.2, contrast 0.7-1.3, noise std 0.05, blur sigma 0.5-1.5;
- BatchNorm + ReLU conv blocks in the decoder, bilinear upsampling in the head; mixed precision (bf16 on 3090, fp16 on P100).

## Data / protocol
Same seeded 300/100/100 patient split ("m25") and the same nested patient subsets (same seeds) as our own CAMUS runs; the authors' split lists are not public,
so numbers are close to, not identical to, the paper's protocol. Dice is computed on the 224x224 resized masks (paper convention).
