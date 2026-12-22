"""Conservative updates to the ownership maps from the current diffusion trajectory."""
import torch

from .routing import estimate


def checkpoints(when, steps):
    # Reserve a few steps after the last update. Do not extrapolate a late first estimate.
    return {round(steps*t) for t in (.18, .38, .62) if when < round(steps*t) < steps-2}


def continuous(old, new):
    """Update matched regions only. Never relabel people based on position."""
    a, b = old.float(), new.float()
    if a.shape != b.shape or not torch.isfinite(b).all() or b.min()<0 or b.sum(0).max()>1.001:
        return old, dict(applied=False, reason="invalid")
    scores = 2*(a @ b.T)/(a.sum(1)[:,None]+b.sum(1)[None,:]).clamp_min(1e-6)
    diag = scores.diag()
    rival = scores.masked_fill(torch.eye(len(a), device=a.device, dtype=torch.bool), -1)
    margin = diag - torch.maximum(rival.amax(0), rival.amax(1))
    info = dict(overlap=diag.tolist(), margin=margin.tolist())
    if diag.min() < .30 or margin.min() < .035:
        return old, dict(info, applied=False, reason="uncertain")
    # Update the envelope independently from ownership. Sharpen disputed boundaries
    # so a moving edge doesn't leave a second, translucent wardrobe behind it.
    blend = .38*a + .62*b
    envelope = blend.sum(0).clamp(0, 1)
    weights = blend.square()
    result = weights/weights.sum(0).clamp_min(1e-8)*envelope
    return result, dict(info, applied=True, change=(result-a).abs().mean().item())


def refine(old, maps, grid, radius, text_cast):
    try:
        proposal, _, _ = estimate(maps, grid, radius, text_cast)
    except ValueError as exc:
        return old, dict(applied=False, reason=str(exc))
    return continuous(old, proposal)
