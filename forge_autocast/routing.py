"""Spatial evidence and low-rank operations, independent of Forge."""
from .language import tr
import math
from collections import defaultdict
from itertools import permutations

import torch
from torch.nn import functional as F
from safetensors import safe_open


class Unroutable(ValueError):
    """Valid text without distinct tokens for attention-based routing."""


def locate(tokenizer, text, words, emphasis):
    def tokens(line):
        seq = tokenizer.tokenize_with_weights(line, disable_weights=emphasis == "None")[0]
        return [(v, w if emphasis != "Ignore" else 1.) for v, w, *_ in seq
                if v not in (tokenizer.end_token, tokenizer.pad_token)]
    full = tokens(text)
    ids = [v for v, _ in full]
    terms = [tokens(w) for w in words]
    hits = []
    for index, term in enumerate(terms):
        needle = [v for v, _ in term]
        other = {v for j, group in enumerate(terms) if j != index for v, _ in group}
        if not needle:
            raise Unroutable(tr("識別語が空です", "The identifier is empty."))
        matches = [i for i in range(len(ids)-len(needle)+1) if ids[i:i+len(needle)] == needle]
        # SentencePiece can merge the final parenthesis and a following
        # comma. Match that full variant but never assign punctuation.
        if not matches and "," in text:
            variant = [v for v, _ in tokens(words[index] + ",")]
            if variant and variant[:len(needle)] != needle:
                matches = [i for i in range(len(ids)-len(variant)+1)
                           if ids[i:i+len(variant)] == variant]
                needle = needle[:next((i for i, (a,b) in enumerate(zip(needle, variant))
                                       if a != b), min(len(needle), len(variant)))]
        if not matches:
            hits.append(None)
            continue
        chosen = [i+j for i in matches for j, v in enumerate(needle)
                  if v not in other and full[i+j][1] > 0]
        if not chosen:
            raise Unroutable(tr("共有語以外の有効なT5トークンがありません。異なる識別語にしてください", "No distinct active T5 tokens. Use different identifiers."))
        hits.append(chosen)
    return hits


def block_sources(count):
    """Physical block to the original 28-block LoRA depth. Do not infer unknown layouts."""
    if count == 28:
        return tuple(range(28))
    if count == 40:
        from backend.nn.anima import BLOCK_MAPPINGS
        sources = tuple(BLOCK_MAPPINGS.get((28, 40), ()))
        if (len(sources) == count and set(sources) == set(range(28))
                and tuple(sorted(sources)) == sources):
            return sources
    raise ValueError(tr("28ブロックのLoRAとモデルの対応表を確認できません", "Could not map the 28 LoRA blocks to this model."))


def adapters(model, paths, strengths):
    sources = block_sources(len(model.blocks))
    targets = defaultdict(list)
    for i, block in enumerate(model.blocks):
        for name, layer in block.named_modules():
            if name in ("mlp.layer1", "mlp.layer2") or (
                name.startswith(("self_attn.", "cross_attn.")) and
                name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "output_proj")):
                key = f"blocks.{sources[i]}.{name}"
                targets[key.replace(".", "_")].append((key, layer))
    table = defaultdict(list)
    stats = []
    for idx, path in enumerate(paths):
        if path is None:
            stats.append({"text_only": True})
            continue
        summary = defaultdict(int)
        coverage = defaultdict(set)
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            used = set()
            for down_key in sorted(k for k in keys if k.endswith((".lora_down.weight", ".lora_A.weight"))):
                prefix, suffix = down_key.rsplit(".", 2)[:2]
                up_key = prefix + (".lora_up.weight" if suffix == "lora_down" else ".lora_B.weight")
                stem = prefix.removeprefix("lora_unet_").removeprefix("diffusion_model.").replace(".", "_")
                if stem not in targets or up_key not in keys:
                    raise ValueError(tr(f"未対応の層または不完全なLoRA {down_key}", f"Unsupported layer or incomplete LoRA {down_key}"))
                key = targets[stem][0][0]
                down, up = f.get_tensor(down_key), f.get_tensor(up_key)
                used.update([down_key, up_key])
                rank = down.shape[0]
                if not (rank and down.ndim == up.ndim == 2 and rank == up.shape[1]
                        and all((up.shape[0], down.shape[1]) == tuple(layer.weight.shape)
                                for _, layer in targets[stem])
                        and down.is_floating_point() and up.is_floating_point()):
                    raise ValueError(tr(f"LoRA形状または型が不一致 {key}", f"LoRA shape or dtype mismatch {key}"))
                alpha_key = prefix + ".alpha"
                alpha = rank
                if alpha_key in keys:
                    alpha = float(f.get_tensor(alpha_key).item())
                    used.add(alpha_key)
                if not math.isfinite(alpha) or alpha <= 0:
                    raise ValueError(tr(f"alpha が不正です {key}", f"Invalid alpha {key}"))
                token = key.endswith(("cross_attn.k_proj", "cross_attn.v_proj"))
                _, number, kind = key.split(".", 2)
                coverage[kind].add(int(number))
                scale = float(strengths[idx]) * alpha / rank
                if len(targets[stem]) != sources.count(int(number)):
                    raise ValueError(tr(f"変換先の層が不足 {key}", f"Missing target layers {key}"))
                summary[f"{'text' if token else 'image'} rank={rank} alpha={alpha:g} scale={scale:g} {down.dtype}"] += len(targets[stem])
                # Copies use the same LoRA weights. Cache one device conversion.
                part = [idx, down, up, scale, token]
                for _, layer in targets[stem]:
                    table[layer].append(part)
            if keys-used:
                raise ValueError(tr(f"未対応キー {len(keys-used)} 件 {sorted(keys-used)[0]}", f"Unsupported keys ({len(keys-used)}), first key {sorted(keys-used)[0]}"))
            for kind, numbers in coverage.items():
                if numbers != set(range(28)):
                    raise ValueError(tr(f"{kind} が {len(numbers)}/28 ブロックのみです。部分LoRAは未対応です", f"Only {len(numbers)}/28 blocks present for {kind}. Partial LoRAs are unsupported."))
            if len(used) == 0 or not any(k.startswith("image") for k in summary):
                raise ValueError(tr("画像層に適用できる標準LoRAがありません", "No compatible LoRA weights for image layers."))
        stats.append(dict(summary))
    return table, stats


def residual(x, y, parts, row, masks, positions):
    """Use the same input for both paths. Update only the positive output row."""
    out = y[row]
    inp = x[row]
    for item in parts:
        idx, down, up, scale, token = item
        if scale == 0:
            continue
        if down.device != inp.device or down.dtype != inp.dtype or up.dtype != inp.dtype:
            down = item[1] = down.to(inp)
            up = item[2] = up.to(inp)
        if token:
            at = positions[idx]
            text = inp.reshape(-1, inp.size(-1))
            output = out.view(-1, out.size(-1))
            delta = F.linear(F.linear(text.index_select(0, at), down), up)
            output.index_add_(0, at, delta, alpha=scale)
        else:
            if inp.ndim not in (2, 4) or math.prod(inp.shape[:-1]) != masks[idx].numel():
                raise ValueError(tr("画像トークンの並びがAnima静止画と異なります", "Unexpected image token layout for an Anima still image."))
            delta = F.linear(F.linear(inp, down), up)
            out.addcmul_(delta, masks[idx].view(*inp.shape[:-1], 1), value=scale)
    return y


def standard(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)


def smooth(v, grid, radius):
    return F.avg_pool2d(v.view(1, len(v), *grid), radius*2+1, 1, radius,
                        count_include_pad=False).reshape(len(v), -1)


def evidence(q, k, features, positions):
    # q/k are one positive row, in [heads, sequence, channels].
    scores = []
    for indices in positions:
        dots = q @ k.index_select(1, indices).transpose(-1, -2)
        scores.append((dots.float()/math.sqrt(q.size(-1))).softmax(1).mean((0, 2)))
    raw = torch.stack(scores)
    response = standard(raw.clamp_min(1e-10).log())
    rival = response.flip(0) if len(response)==2 else (response.sum(0)-response)/max(len(response)-1, 1)
    contrast = response - rival*.8
    anchors = contrast.topk(max(4, q.size(1)//32), dim=1).indices
    z = features.float()
    z = F.normalize(z - z.mean(0))
    prototypes = F.normalize(z[anchors].mean(1))
    return response, standard(prototypes @ z.T)


def estimate(maps, grid, radius, text_cast=False):
    if not maps:
        raise ValueError(tr("Cross Attentionの正条件に到達しませんでした", "Positive cross-attention was not reached."))
    qk, similarity = (torch.stack(items).mean(0) for items in zip(*maps))
    if len(qk) > 2 or text_cast:
        return estimate_group(qk, similarity, grid, radius, text_cast)
    if not torch.isfinite(qk).all() or (qk[0]-qk[1]).std() < 0.01:
        raise ValueError(tr("識別語の反応が区別できません。異なる語を指定してください", "Use identifiers with distinct attention signals."))
    semantic = standard(smooth(qk, grid, max(1, radius)))
    visual = standard(smooth(similarity, grid, radius))
    contrast = semantic - .68*semantic.flip(0)
    h, w = grid
    y, x = torch.meshgrid(torch.arange(h, device=qk.device)/h,
                          torch.arange(w, device=qk.device)/w, indexing="ij")
    coords = torch.stack((y.flatten(), x.flatten()), -1)
    peaks = contrast.topk(max(4, h*w//25), dim=1).indices
    centers = coords[peaks].mean(1)
    joint = smooth(semantic, grid, max(2, radius)).mean(0)
    first = joint.argmax()
    other = joint.masked_fill((coords-coords[first]).norm(dim=1) < .26, -torch.inf)
    second = other.argmax()
    shared_peak = False
    for attempt, weight in enumerate((0.48, 0.18)):
        if attempt:
            if other[second] < .65:
                continue
            centers = torch.stack((coords[first], coords[second]))
            near = (coords[None, :, :]-centers[:, None, :]).norm(dim=2) < .1
            differential = contrast[0]-contrast[1]
            support = (near*differential).sum(1)/near.sum(1).clamp_min(1)
            if abs(support[0]-support[1]) < .075:
                continue
            centers = centers[support.argsort(descending=True)]
        if (centers[0]-centers[1]).norm() < .11:
            continue
        offset = coords.unsqueeze(0)-centers[:, None, :]
        dy = offset[:, :, 0]
        if shared_peak and abs(centers[0, 1]-centers[1, 1]) > .2:
            dy = dy.clamp(max=.08)
        dist = (dy.square()*.45 + offset[:, :, 1].square()).sqrt()
        signal = semantic*(1-weight) + visual*weight
        diff = signal[0]-signal[1]
        if diff.std() < 0.09:
            continue
        locality = 8. if shared_peak else (7. if attempt else 4.8)
        ownership = torch.sigmoid(5*(.6*standard(diff)+locality*(dist[1]-dist[0])))
        # A hair-versus-clothing split can have balanced mass even though both
        # distinct identity peaks are assigned to the same person.
        if not attempt and other[second] > 1 and (ownership[first]-.5)*(ownership[second]-.5) > 0:
            shared_peak = True
            continue
        foreground = ((semantic.amax(0)+.68)*1.7).clamp(0, 1)
        result = torch.stack((ownership, 1-ownership))*foreground
        mass = result.mean(1)
        centroids = (result @ coords)/result.sum(1, keepdim=True).clamp_min(1e-6)
        separation = (centroids[0]-centroids[1]).norm()
        if (torch.isfinite(result).all() and mass.min() > .055 and mass.max() < .88
                and mass.min() > .12*mass.max() and result.amin(0).mean() < .16
                and separation > .075 and result.sum(0).max() <= 1.00001):
            return result, qk, dict(mass=mass.tolist(), distance=separation.item(), retry=attempt, shared_peak=shared_peak)
    raise ValueError(tr("2人の領域を分離できません。構図・識別語・推定ステップを変更してください", "Cannot separate the two regions. Adjust composition, identifiers or estimation step."))


def exclusive_masks(signal, foreground):
    """At most one person's update per patch. Preserve graded background coverage."""
    value, index = signal.max(0, keepdim=True)
    unique = (signal == value).sum(0, keepdim=True) == 1
    return torch.zeros_like(signal).scatter_(0, index, unique * foreground)


def assign_peaks(scores, realigned):
    n = len(scores)
    free = set(range(n))
    ordered = [-1]*n
    for _ in range(n):
        i, j = max(((i, j) for i in range(n) if ordered[i] < 0 for j in free),
                   key=lambda ij: float(scores[ij]))
        ordered[i] = j
        free.remove(j)
    if n != 3:
        return ordered, False

    # Compare the strongest matches with the best joint assignment.
    def total(order):
        return sum(float(scores[i, j]) for i, j in enumerate(order))
    best = list(max(permutations(range(3)), key=total))
    if realigned:
        # The previous centers are no longer valid after replacing a peak.
        return best, True
    # With stable peaks, avoid sharpening a disputed assignment.
    return ordered, ordered == best


def trio_peaks(response, coords, initial):
    """A bright jacket below a face can outscore a third, less salient head."""
    if torch.pdist(coords[initial, 1:]).min() > .25/math.sqrt(3):
        return initial
    ref_y = coords[initial[0], 0]
    available = response.masked_fill((coords[:, 0]-ref_y).abs() > .17, -torch.inf)
    points = []
    for _ in range(3):
        pos = available.argmax()
        points.append(pos)
        available = available.masked_fill((coords[:, 1]-coords[pos, 1]).abs() < .19, -torch.inf)
    # Retain staggered groups when there is no comparably strong alternative.
    ids = torch.stack(points)
    weakest = response[ids].min()
    if (torch.pdist(coords[ids, 1:]).min() >= .19 and weakest > .65
            and weakest >= .64 * response[initial].min()):
        return ids
    return initial


def estimate_group(qk, visual, grid, radius, text_cast=False):
    """For three or more subjects, match separated semantic peaks to unique words."""
    n = len(qk)
    h, w = grid
    if n > h*w or not torch.isfinite(qk).all() or torch.pdist(qk).min() < .01:
        raise ValueError(tr("複数人物の識別語の反応を区別できません", "Cannot distinguish the attention signals for these people."))
    y, x = torch.meshgrid(torch.arange(h, device=qk.device)/h,
                          torch.arange(w, device=qk.device)/w, indexing="ij")
    coords = torch.stack((y.flatten(), x.flatten()), -1)
    semantic = standard(smooth(qk, grid, max(1, radius)))
    similarity = standard(smooth(visual, grid, radius))
    exclusive = semantic - semantic.mean(0)
    for attempt, span in enumerate((.40, .29)):
        joint = smooth(semantic, grid, max(1, radius)).mean(0)
        response = joint
        peaks = []
        for _ in range(n):
            index = joint.argmax()
            if joint[index] < .25:
                break
            center = coords[index]
            peaks.append(index)
            joint = joint.masked_fill((coords-center).norm(dim=1) < span/math.sqrt(n), -torch.inf)
        if len(peaks) < n:
            continue
        initial = torch.stack(peaks)
        ids = trio_peaks(response, coords, initial) if n == 3 else initial
        reassigned = ids is not initial
        centers = coords[ids]
        near = ((coords[None]-centers[:, None]).norm(dim=2) < .14/math.sqrt(n)).float()
        support = exclusive @ F.normalize(near, p=1).T
        scores = support.detach().cpu()
        ordered, sharpen = assign_peaks(scores, reassigned)
        if float(scores[range(n), ordered].mean()) < .02:
            continue
        offset = coords[None]-centers[ordered, None]
        # Below distinct peaks, identity should not migrate to a neighbour
        # just because the neighbour's face is slightly lower in the frame.
        lateral = bool(torch.pdist(centers[:, 1:]).min() > .25/math.sqrt(n))
        dy = offset[:,:,0]
        if lateral:
            dy = dy.clamp(max=.08)
        dist = (dy.square()*.48 + offset[:,:,1].square()).sqrt()
        score = .65*semantic + .35*similarity
        if lateral:
            score = .60*torch.tanh((score-score.mean(0))/.60)
        signal = score - ((8 if lateral else 6)+attempt)*dist
        foreground = ((semantic.amax(0)+.52)*1.65).clamp(0,1)
        if text_cast and lateral:
            # Hair anchors give little direct response on clothing. Carry ownership
            # below each peak while keeping the border soft and the upper background free.
            coverage = (1.3 - 2.25 * math.sqrt(n) * dist.min(0).values).clamp(0, 1)
            foreground = torch.maximum(foreground, coverage)
        soft = (signal*5).softmax(0)*foreground
        # Evaluate ambiguity before making a discrete choice.
        if (foreground-soft.amax(0)).mean() >= .18:
            continue
        masks = exclusive_masks(signal, foreground) if sharpen else soft
        mass = masks.mean(1)
        centroids = (masks @ coords)/masks.sum(1, keepdim=True).clamp_min(1e-6)
        gap = torch.pdist(centroids).min()
        if (torch.isfinite(masks).all() and mass.min() > .09/n and mass.max()<.84
                and gap>.09/math.sqrt(n) and masks.amax(1).min()>.6
                and masks.sum(0).max() <= 1.00001):
            return masks, qk, dict(mass=mass.tolist(), distance=gap.item(), retry=attempt, lateral=lateral,
                                   realigned=reassigned, exclusive=sharpen)
    raise ValueError(tr(f"{n}人の領域を推定できません。人数や構図、推定ステップを確認してください", f"Cannot separate {n} regions. Check the count, composition and estimation step."))
