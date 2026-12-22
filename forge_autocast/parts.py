"""Sampling-lifetime anatomical cues. The probe never contributes a value to image attention."""
from .language import tr
import math

import torch

from .routing import locate, standard

CUES = ("face", "eyes", "mouth", "hair", "bangs", "head", "shirt", "jacket", "waist",
        "shoulders", "body", "arms", "hands", "background")


def encode(model):
    from modules.prompt_parser import SdConditioning
    encoder = model.text_processing_engine_qwen
    line = ", ".join(CUES)
    hits = locate(encoder.t5_tokenizer, line, CUES, encoder.emphasis.name)
    if not all(hits):
        raise ValueError(tr("部位の推定用トークンを確認できません", "Could not identify the tokens used to locate body parts."))
    ctx = model.get_learned_conditioning(SdConditioning([line]))[0].detach().unsqueeze(0)
    if ctx.ndim != 4 or ctx.size(2) <= max(map(max, hits)):
        raise ValueError(tr("部位の推定用条件の長さが不正です", "Invalid conditioning length for body part detection."))
    weights = torch.zeros(len(hits), ctx.size(2))
    for i, group in enumerate(hits):
        weights[i, group] = 1.0 / len(group)
    return ctx, weights


def maps(q, k, weights):
    keys = weights.to(k) @ k
    scores = (q @ keys.transpose(-2, -1)).float() / math.sqrt(q.size(-1))
    return standard(scores.softmax(1).mean(0).T.clamp_min(1e-10).log())



def fit(signals, old, identities, grid):
    """Find separated heads, assign one owner per peak and extend towards clothing."""
    from itertools import permutations
    from .routing import smooth
    n = len(old)
    h, w = grid
    response = standard(smooth(signals.mean(0), grid, max(1, min(grid)//40)))
    face = standard(.35*response[0] + .45*response[1] + .20*response[2])
    hair = standard(.65*response[3] + .35*response[4] - .20*face)
    coat = standard(.45*response[6] + .55*response[7] + .20*response[8] - .22*face)
    cues = torch.stack((face, hair, coat))
    parts = torch.softmax(torch.cat((2.25*cues, torch.ones_like(face[None])*1.7)), 0)[:3]
    if n > 4 or not torch.isfinite(cues).all():
        return old, parts, dict(applied=False, reason="unsupported")
    ratio = math.sqrt(h*w)
    y, x = torch.meshgrid(*[(torch.arange(s, device=old.device)+.5)/ratio for s in grid], indexing="ij")
    coords = torch.stack([x.flatten(),y.flatten()], dim=1)
    scale = 1 / math.sqrt(n)
    peak = standard(smooth(face[None], grid, max(1, min(grid)//36)))[0]
    local_max = torch.nn.functional.max_pool2d(peak.view(1,1,h,w), 7, 1, 3).flatten()
    candidates = peak.masked_fill(peak < local_max, -torch.inf)
    centers = []
    for _ in range(n):
        p = candidates.argmax()
        centers.append(p)
        distance = (coords-coords[p]).square().sum(1)
        candidates = candidates.masked_fill(distance < (.29*scale)**2, -torch.inf)
    ids = torch.stack(centers)
    # Reject a missing head, or an extra peak nearly as strong as the weakest face.
    weakest = peak[ids].min()
    if weakest < 1.1 or candidates.amax() >= .75*weakest:
        return old, parts, dict(applied=False, reason="count")
    delta = coords[None]-coords[ids, None]
    dist = delta.square().sum(2)
    weights = torch.softmax(peak[None]*1.3 - dist/(scale*.17)**2, 1)
    points = weights @ coords
    if torch.pdist(points).min() < .30*scale:
        return old, parts, dict(applied=False, reason="peaks")
    support = old.float() @ weights.T
    scores = (support + .16*(identities @ weights.T).tanh()).cpu().tolist()
    def score(order):
        return sum(scores[i][j] for i, j in enumerate(order))
    first, second = sorted(permutations(range(n)), key=score, reverse=True)[:2]
    order = list(first)
    if score(first)-score(second) < .10 or min(scores[i][j] for i, j in enumerate(first)) < .075:
        return old, parts, dict(applied=False, reason="uncertain")
    points = points[order]
    displacement = (coords[None] - points[:, None])/scale
    dx, dy = displacement.unbind(-1)
    def pull(heat, prior):
        affinity = torch.softmax(heat.clamp(-2, 3)*1.35 - prior, 1)
        return affinity @ coords

    # Hair is allowed to spread farther above the eyes; shoulders can tilt.
    hair_pts = pull(hair, (dx/.23).square()+((dy+.13)/.24).square())
    torso_pts = pull(coat, (dx/.25).square()+((dy-.45)/.30).square()+3*(-dy).clamp(min=0))
    hair_dist = ((coords[None] - hair_pts[:,None])/scale).square().sum(-1)
    slope = ((torso_pts[:,0]-points[:,0])/scale).clamp(-.17,.17)
    body_dx = dx - slope[:,None]*(dy/.45).clamp(0,1.3)
    face_dist = dx.square()+dy.square()
    body_dist = body_dx.square() + 1.6*(.25-dy).clamp(min=0).square() + .07*dy.clamp(min=0).square()
    distance = torch.stack((face_dist, .7*hair_dist+.3*face_dist, body_dist))
    coverage = (1.6 - distance.amin(1)*6.5).clamp(0, 1)
    membership = (old.float() * 1.0 - 26*distance).softmax(1)
    active = coverage*parts
    owned = (membership*active[:,None]).sum(0)
    result = old.float()*(1-active.sum(0)).clamp_min(0) + owned
    # BF16 conversion can put a blended boundary a fraction above one.
    result /= result.sum(0, keepdim=True).clamp_min(1.)
    if (not torch.isfinite(result).all() or result.min() < -.0001
            or result.sum(0).max() > 1.001 or result.mean(1).min() < .08/n):
        return old, active, dict(applied=False, reason="mass")
    info = dict(applied=True, heads=(points*ratio/points.new_tensor([w,h])).tolist(),
                mass=result.mean(1).tolist())
    return result, active, info
