"""Structure-supervised objective used to train the archived multiband model."""

import torch
from torch.nn import functional as F


def local_ssim(prediction, target):
    pred_mean = F.avg_pool2d(prediction, 5, stride=1)
    target_mean = F.avg_pool2d(target, 5, stride=1)
    pred_var = (F.avg_pool2d(prediction.square(), 5, stride=1) - pred_mean.square()).clamp_min(0)
    target_var = (F.avg_pool2d(target.square(), 5, stride=1) - target_mean.square()).clamp_min(0)
    covariance = F.avg_pool2d(prediction * target, 5, stride=1) - pred_mean * target_mean
    numerator = (2 * pred_mean * target_mean + .0001) * (2 * covariance + .0009)
    denominator = (pred_mean.square() + target_mean.square() + .0001) * (pred_var + target_var + .0009)
    return (numerator / denominator).mean()


def training_loss(prediction, target, raw):
    error = prediction - target
    pixel_loss = (error.square().mean((1, 2, 3)) + .0001).log().mean() + 2 * error.abs().mean()
    base = pixel_loss + .8 * (1 - local_ssim(prediction.clamp(0, 1), target))

    weights = prediction.new_tensor([.2126, .7152, .0722])[None, :, None, None]
    luma = [(tensor * weights).sum(1) for tensor in (prediction, target, raw)]
    edge_losses = []
    for dim in (-1, -2):
        pred_edge, target_edge, raw_edge = [value.diff(dim=dim) for value in luma]
        trusted = (target_edge * raw_edge > 0) & (raw_edge.abs() >= .035) & (target_edge.abs() >= .035)
        reference = torch.minimum(target_edge.abs(), raw_edge.abs())
        violation = (reference - pred_edge * target_edge.sign()).clamp_min(0)
        edge_losses.append((violation * trusted).sum() / trusted.sum().clamp_min(1))
    return base + 2 * sum(edge_losses)
