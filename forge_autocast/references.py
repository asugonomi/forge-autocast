"""Job-local reference input and target-only attention. No host imports."""
import base64
import io
import json
import math
import re
from dataclasses import dataclass

import torch
from PIL import Image, ImageOps

from .language import tr
from .placement import unique_pairs


# Normalize UI and API spellings to the adapter's native mode identifiers.
_MODES = {"char": "char", "character": "char", "style": "style",
          "cs": "cs", "both": "cs", "character & style": "cs"}


@dataclass(frozen=True)
class Reference:
    index: int
    uid: str
    weight: float
    image: Image.Image
    mode: str = "char"


def _picture(blob):
    # Web clients normally downsample first. API clients may send the original.
    # Keep Pillow's decompression-bomb checks, and release each full decode
    # before loading the next subject. SnapRef then encodes at 0.4 MP.
    with Image.open(io.BytesIO(blob), formats=["PNG", "JPEG", "WEBP"]) as im:
        if getattr(im, "is_animated", False):
            raise ValueError
        scale = min(1., 2048 / max(im.size), math.sqrt(1024**2 / (im.width * im.height)))
        if scale < 1:
            im.thumbnail(tuple(max(1, round(s * scale)) for s in im.size), Image.Resampling.LANCZOS)
        return ImageOps.exif_transpose(im).convert("RGB")


def decode(raw):
    bad = tr("静止画のPNG・JPEG・WebPを選び直してください",
             "Reselect a still PNG, JPEG or WebP image.")
    # Aggregate wire-size limit for untrusted API requests, not an upload
    # resolution restriction. The browser sends only compact previews.
    if isinstance(raw, str) and len(raw) > 128 * 1024**2:
        raise ValueError(tr("参照データが大きすぎます。画像を縮小して再送してください",
                            "Reduce the combined image payload before retrying."))
    if not isinstance(raw, str):
        raise ValueError(bad)
    if raw == "pending" or raw.startswith("reselect:"):
        raise ValueError(tr("SnapRefで参照画像を選択し、読み込み完了後に生成してください",
                            "Select an image for each active SnapRef field and wait for it to load."))
    try:
        data = json.loads(raw, object_pairs_hook=unique_pairs)
        if (not isinstance(data, dict) or data.get("v") != 1 or
                data.get("precision", "bf16") not in ("bf16", "fp8") or
                not isinstance(data.get("people"), dict) or len(data["people"]) > 4):
            raise ValueError
        rows = []
        for key, entry in sorted(data["people"].items()):
            if not re.fullmatch("[A-D]", key) or not isinstance(entry, dict):
                raise ValueError
            weight = entry.get("strength", 1)
            if type(weight) not in (int, float) or not 0 <= weight <= 2:
                raise ValueError
            if not weight:
                continue
            uid = entry.get("id", key)
            if not isinstance(uid, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", uid) or any(r.uid == uid for r in rows):
                raise ValueError
            name = entry.get("mode", "char")
            mode = _MODES.get(name.strip().lower()) if isinstance(name, str) else None
            if mode is None:
                bad = tr(f"{key} の参照モードは char、style、cs のいずれかを指定してください",
                         f"Use char, style or cs for the reference mode in {key}.")
                raise ValueError
            image = _picture(base64.b64decode(entry["image"], validate=True))
            rows.append(Reference(ord(key)-65, uid, float(weight), image, mode))
        return data.get("precision", "bf16"), rows
    except (TypeError, ValueError, KeyError, RecursionError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(bad) from exc


def gates(mask, indices, count):
    if (mask.ndim != 2 or mask.size(1) != count or not torch.isfinite(mask).all()
            or not indices or min(indices) < 0 or max(indices) >= mask.size(0)):
        raise ValueError("AutoCast: invalid target mask")
    # Only the winning subject may read a reference. Fade uncertain boundaries.
    values, owners = mask.float().max(0)
    gain = ((values - .5)*2).clamp(0, 1)
    result = torch.stack([gain * (owners == i) for i in indices])
    if (result.amax(1) == 0).any():
        raise ValueError(tr("参照領域が空です。位置を離してください", "Empty reference region. Move the markers apart."))
    return result


def route(q, k, v, kv, sizes, biases, weights, row, lse):
    """Independent target + one-reference attention, sharing the target normalizer."""
    if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or row not in range(len(q))
            or weights.shape != (len(sizes), q.shape[1]) or len(sizes) != len(biases)
            or any(s <= 0 for s in sizes) or len(kv) != 2 or
            any(t.shape != (1, sum(sizes), *q.shape[2:]) or t.device != q.device for t in kv)
            or q.dtype != k.dtype or q.dtype != v.dtype):
        raise ValueError("AutoCast: invalid reference K/V layout")
    query = q.transpose(1, 2)
    base, norm = lse(query, k.transpose(1, 2), v.transpose(1, 2))
    out = base.clone()
    start = 0
    for size, bias, gate in zip(sizes, biases, weights):
        keys, vals = (t[:, start:start+size].transpose(1, 2).to(q.dtype) for t in kv)
        part, logz = lse(query[row:row+1], keys, vals)
        ratio = torch.sigmoid(logz[0] + bias - norm[row])
        delta = (part[0] - base[row]) * ratio
        out[row].add_(torch.where(gate[None, :, None] > 0, delta * gate[None, :, None], 0.))
        start += size
    return out.transpose(1, 2).reshape(*q.shape[:2], -1).to(q.dtype)
