from einops import rearrange
import torch


def off_diagonal(x):
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def barlow_loss(
    features_1: torch.Tensor,
    features_2: torch.Tensor,
    lambda_param: float,
    device: torch.device,
    valid_mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
):
    features_1 = rearrange(features_1, "b c h w -> (b h w) c")
    features_2 = rearrange(features_2, "b c h w -> (b h w) c")
    w = rearrange(weights, "b c h w -> (b h w c)") if weights is not None else None
    if valid_mask is not None:
        # keep only pixels that carry image content in both views (b 1 h w, bool)
        keep = rearrange(valid_mask, "b c h w -> (b h w c)")
        features_1 = features_1[keep]
        features_2 = features_2[keep]
        if w is not None:
            w = w[keep]
    if w is not None:
        # EXPLORATORY pixel-weighted Barlow Twins: weighted batch statistics and weighted cross-correlation
        w = (w / w.sum()).unsqueeze(1)
        def _z(f):
            mu = (w * f).sum(0, keepdim=True)
            var = (w * (f - mu) ** 2).sum(0, keepdim=True)
            return (f - mu) / torch.sqrt(var + 1e-5)
        z1, z2 = _z(features_1), _z(features_2)
        c = (z1 * w).T @ z2
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()
        return on_diag + lambda_param * off_diag

    bn = torch.nn.BatchNorm1d(features_1.shape[1], affine=False).to(device)

    features_1 = bn(features_1)
    features_2 = bn(features_2)

    c = features_1.T @ features_2

    c.div_(features_1.shape[0])

    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()

    off_diag = off_diagonal(c).pow_(2).sum()

    loss = on_diag + lambda_param * off_diag

    return loss


def barlow_loss_3d(
    features_1: torch.Tensor,
    features_2: torch.Tensor,
    lambda_param: float,
    device: torch.device,
):
    bn = torch.nn.BatchNorm1d(features_1.shape[1], affine=False).to(device)

    features_1 = bn(features_1)
    features_2 = bn(features_2)

    c = features_1.T @ features_2

    c.div_(features_1.shape[0])

    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()

    off_diag = off_diagonal(c).pow_(2).sum()

    loss = on_diag + lambda_param * off_diag

    return loss
