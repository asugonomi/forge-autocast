"""Free positioning with the same coordinate system as the old five cell centers."""
from .language import tr
import json
import math

import torch

from .routing import smooth, standard

SIZE = 5


def unique_pairs(entries):
    if len(entries) != len(dict(entries)):
        raise ValueError(tr("設定に同じ項目が複数あります", "A setting appears more than once."))
    return dict(entries)


def parse(raw, count):
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        if len(raw) > 2048:
            raise ValueError(tr("位置情報が長すぎます", "Placement data is too long."))
        try:
            raw = json.loads(raw, object_pairs_hook=unique_pairs)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(tr("位置情報を読み取れません。配置をリセットしてください", "Cannot read placement data. Reset the positions.")) from exc
    if not isinstance(raw, dict):
        raise ValueError(tr("位置情報は入力欄の英字ごとに指定してください", "Use a field letter for each position."))
    points = {}
    used = {}
    for key, value in raw.items():
        if not isinstance(key, str) or len(key) != 1 or not "A" <= key <= "Z" or ord(key)-65 >= count:
            raise ValueError(tr("配置に対応する入力がありません。欄にタグを入れるか、位置を解除してください", "Add tags to the corresponding field or clear its position."))
        if (not isinstance(value, list) or len(value) not in (2, 3)
                or (len(value) == 3 and value[2] != "item")
                or any(type(v) not in (int, float) or not .5 <= v <= SIZE+.5 for v in value[:2])):
            raise ValueError(tr(f"{key} の位置を配置図の内側に指定してください", f"Move {key} inside the placement square."))
        # Legacy 1..5 still mean 10%, 30%, ..., 90%. Fractional values
        # interpolate between them. Compare at the precision written to PNG.
        xy = tuple(round(v, 3) for v in value[:2])
        if xy in used:
            raise ValueError(tr(f"{key} と {used[xy]} の位置を少し離してください", f"Move {key} and {used[xy]} farther apart."))
        points[key] = [*xy, *value[2:]]
        used[xy] = key
    return points


def item_ids(points):
    return {ord(k)-65 for k, v in points.items() if len(v) == 3}


def _grid(grid, device):
    h, w = grid
    y, x = torch.meshgrid(*[(torch.arange(n, device=device, dtype=torch.float32)+.5)/n
                            for n in (h, w)], indexing="ij")
    return torch.stack([x.flatten(), y.flatten()], -1)


def stacked(points):
    # A little vertical jitter while dragging should not turn a row into a group.
    levels = [v[1] for v in points.values()]
    return bool(levels) and max(levels)-min(levels) >= .5


def _target(entry):
    return [(i-.5)/SIZE for i in entry[:2]]


def steer(points, grid, device):
    """Bound the push on each subject's distinctive keys before the layout settles."""
    xy = _grid(grid, device)
    w_h = xy.new_tensor(grid[::-1]) / math.sqrt(math.prod(grid))
    fields = {}
    for label, entry in points.items():
        delta = (xy - xy.new_tensor(_target(entry))) * w_h
        sigma = .145 if len(entry) == 3 else .235
        proximity = torch.exp(-delta.square().sum(1) / (2*sigma**2))
        fields[ord(label)-65] = (proximity - .46) * (6.0 if len(entry) == 3 else 4.5)
    return fields


def layout(maps, grid, radius, points):
    """Guide ownership with soft distances. Unplaced rows follow their own responses."""
    if not maps:
        raise ValueError(tr("位置の推定に必要な反応を取得できません", "No attention signals available for placement."))
    qk, visual = (torch.stack(group).float().mean(0) for group in zip(*maps))
    cues = standard(smooth(qk, grid, max(1, radius)))
    features = standard(smooth(visual, grid, radius))
    mask, focus = _weights(grid, points, cues, features)
    return mask, qk, dict(centers_xy=focus.tolist(), mass=mask.mean(1).tolist(), points=points)


def fallback(grid, count, points, device):
    """Fill unplaced slots from left to right, reserving explicit points first."""
    if count == 1 and not points:
        return torch.ones(1, math.prod(grid), device=device)
    slots = [[.5 + SIZE*(i+.5)/count, 2.5] for i in range(count)]
    for x, y, *_ in sorted(points.values()):
        slots.remove(min(slots, key=lambda p: abs(p[0]-x)))
    centers = dict(points)
    for i in range(count):
        key = chr(65+i)
        if key not in centers:
            centers[key] = slots.pop(0)
    return initial(grid, centers, device)


def initial(grid, points, device):
    """For a complete tag-only cast, neutral evidence gives a prior at step zero."""
    neutral = torch.zeros(len(points), math.prod(grid), device=device)
    return _weights(grid, points, neutral, neutral)[0]


def _weights(grid, points, cues, features):
    n = len(cues)
    xy = _grid(grid, cues.device)
    ratio = xy.new_tensor(grid[::-1]) / math.sqrt(math.prod(grid))
    items = item_ids(points)
    size = .335 / math.sqrt(max(1, n - len(items)))
    centers = [None] * n
    for label, entry in points.items():
        centers[ord(label)-65] = xy.new_tensor(_target(entry))
    # Let the most distinctive free subject choose first; a reserved point cannot
    # be recycled as another person's peak.
    if len(points) < n:
        keys = .65*cues + .35*features
        score = keys - .6*(keys.sum(0)-keys)/max(n-1, 1)
        busy = torch.zeros(len(xy), device=xy.device, dtype=torch.bool)
        def reserve(center):
            busy.logical_or_(((xy-center)*ratio).square().sum(1) < (.85*size)**2)
        for center in centers:
            if center is not None:
                reserve(center)
        free = [i for i, p in enumerate(centers) if p is None]
        for _ in range(len(free)):
            choices = score[free].masked_fill(busy, -torch.inf)
            peak = int(choices.argmax())
            person = free.pop(peak//len(xy))
            centers[person] = xy[peak % len(xy)]
            reserve(centers[person])

    focus = torch.stack(centers)
    dx, dy = ((xy[None] - focus[:, None])*ratio).unbind(-1)
    obj = torch.tensor([i in items for i in range(n)], device=xy.device)[:, None]
    # Body extends below a head. Props have a more compact, isotropic field.
    up = dy.clamp(max=0) / (size*1.12)
    down = dy.clamp(min=0) / (size*2.5)
    cost = (dx/size).square()+up.square()+down.square()
    cost = torch.where(obj, (dx.square()+dy.square())/.157**2, cost)
    signal = -cost*2.25 + (.46*cues + .28*features).clamp(-1.15, 1.15)
    cover = torch.sigmoid(2.0*(2.55-cost) + .4*cues)
    mask = signal.softmax(0)*cover.amax(0)
    if not torch.isfinite(mask).all() or mask.mean(1).min() < .008:
        raise ValueError(tr("位置が近すぎるか、領域を区別できません。配置を離してください", "Regions overlap too closely. Move the markers farther apart."))
    return mask, focus


def single_field(entry, shape, device):
    """A bounded early offset that falls to zero at each image border."""
    xy = _grid(shape, device).reshape(1, *shape, 2)
    target = xy.new_tensor(_target(entry))
    movement = (target-.5).clamp(-.25,.25)
    return 2*(xy-4*xy*(1-xy)*movement*.39)-1


def guide_single(x, velocity, sigma, grid, gain):
    """Transport the positive estimate only, without resampling the noise itself."""
    from torch.nn import functional as F
    if x.ndim != 4 or x.size(1) != 1 or velocity.shape != x.shape or tuple(x.shape[-2:]) != grid.shape[1:3]:
        raise ValueError(tr("位置指定の画像サイズが一致しません", "The placement grid does not match the image size."))
    sigma = sigma.float().clamp_min(1e-4)
    clean = (x.float()-sigma*velocity.float()).squeeze(1)
    shifted = F.grid_sample(clean[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    return (velocity.float() + (clean-shifted).unsqueeze(1)*gain/sigma).to(velocity)


def _columns(points, heads):
    """Accept a flattened group only when every requested column has exactly one face."""
    targets = [points[chr(65+i)] for i in range(len(points))]
    # Only the optional row-matching heuristic needs a column. Keep the
    # actual coordinates for all distances and attention weights.
    columns = [min(SIZE, int(p[0]+.5)) for p in targets]
    levels = [p[1] for p in targets]
    if len(set(columns)) != len(points) or max(levels)-min(levels) < 2:
        return None
    heights = [y for x,y in heads]
    if max(heights)-min(heights) > 1.25/SIZE:
        return None
    actual = {int(x*SIZE)+1:i for i,(x,y) in enumerate(heads)}
    if set(columns) != set(actual):
        return None
    order = [actual[col] for col in columns]
    if any(abs(heads[j][1]-_target(p)[1]) > 2.25/SIZE for p,j in zip(targets,order)):
        return None
    return order


def follow(signals, current, grid, points):
    """Match observed head responses to requested anchors globally or keep the draft."""
    from itertools import permutations
    from torch.nn import functional as F
    n = len(current)
    if not (2 <= n <= 4 and len(points) == n and not item_ids(points)):
        return current, dict(applied=False, reason="layout")
    h, w = grid
    cues = standard(smooth(signals.mean(0), grid, max(1,min(grid)//40)))
    # Eyes, mouth and hair should outweigh competing responses on a collar.
    score = (.34*cues[0]+.44*cues[1]+.22*cues[2]+.10*cues[3]+.05*cues[4]
             -.10*cues[6]-.13*cues[7]-.09*cues[8])
    peak = standard(smooth(score[None],grid,1))[0]
    xy = _grid(grid, current.device)
    ratio = xy.new_tensor([w,h]) / math.sqrt(h*w)
    maxima = F.max_pool2d(peak.view(1,1,h,w), 7, 1, 3).flatten()
    choices = peak.masked_fill(peak < maxima, -torch.inf)
    found, values = [], []
    for _ in range(n):
        pos = choices.argmax()
        found.append(xy[pos])
        values.append(choices[pos])
        distance = ((xy-xy[pos])*ratio).square().sum(1)
        choices = choices.masked_fill(distance < .09/n, -torch.inf)
    weakest = torch.stack(values).min()
    if weakest < 1.25 or choices.max() > .86*weakest:
        return current, dict(applied=False, reason="confidence")
    # Up to 24 assignments. Reject distant faces or a near tie.
    observed = torch.stack(found)
    requested = xy.new_tensor([_target(points[chr(65+i)]) for i in range(n)])
    dist = (((requested[:,None] - observed[None])*ratio)**2).sum(-1).cpu().tolist()
    def loss(order):
        return sum(dist[i][j] for i,j in enumerate(order))
    first, second = sorted(permutations(range(n)),key=loss)[:2]
    # A compact row can be much higher than requested. If every face has
    # a unique column, vertical distance alone should not swap two people.
    columns = _columns(points, observed.tolist())
    by_column = columns is not None
    if by_column:
        first = columns
    elif loss(second)-loss(first)<.021 or max(dist[i][j] for i,j in enumerate(first))>.112:
        return current, dict(applied=False,reason="ambiguous")
    aligned = observed[list(first)]
    delta = (xy[None]-aligned[:,None])*ratio
    dx, dy = delta.unbind(-1)
    r = .30/math.sqrt(n)
    # A face and the hair above it take priority over a torso behind it.
    skin = (dx.square()+dy.square())/r**2
    upper = (dx.square()+(dy+r*.35).square())/r**2
    center = dx - .34*(aligned[:,0:1]-.5)*dy.clamp(0,.5)
    torso = (center/r).square() + (dy.clamp(max=0)/r).square() + .25*(dy.clamp(min=0)/r).square()
    heat = .61*cues[3]+.39*cues[4]
    active = torch.sigmoid(3*(torch.maximum(score,heat)-.3))
    proximity = torch.sigmoid(4*(1.45-skin.amin(0)))
    local = torch.minimum(skin,.72*upper+.28*skin)
    weights = (-local*3.9).softmax(0)
    full = (-torso*4.6).softmax(0)
    envelope = current.float().sum(0).clamp(0,1)
    guidance = torch.maximum(active*proximity, torch.sigmoid(4*(1.12-skin.amin(0))))
    new = (full*(1-guidance)+weights*guidance)*torch.maximum(envelope,guidance)
    new /= new.sum(0, keepdim=True).clamp_min(1.)
    if not torch.isfinite(new).all() or new.mean(1).min()<.016:
        return current, dict(applied=False,reason="invalid")
    return new, dict(applied=True,heads=aligned.tolist(),mass=new.mean(1).tolist(),by_column=by_column)
