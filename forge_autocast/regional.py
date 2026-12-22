"""Optional per-person positive conditions for Anima cross attention."""
from .language import tr
import re

import torch

from .routing import Unroutable, locate, residual


def parse_lines(text, count=None, *, allow_lora=False):
    values = [""] * (26 if count is None else count)
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"\s*([A-Za-z])\s*[:：]\s*(.+?)\s*", line)
        if not m or not m[2].strip():
            raise ValueError(tr("人物別プロンプトは「A: red sweater」の形式で1人1行にしてください", "Enter one person per line, for example A: red sweater."))
        i = ord(m[1].upper()) - ord("A")
        if i >= len(values) or values[i]:
            raise ValueError(tr(f"人物別プロンプトの {m[1]} が重複しているか対象外です", f"Duplicate or invalid field {m[1]}."))
        if not allow_lora and re.search(r"[<>]", m[2]):
            raise ValueError(tr("旧形式の追加タグにLoRAは使えません。人物別プロンプトにまとめて入力してください", "Move LoRAs from legacy tags to the individual prompts."))
        if re.search(r"\b(?:BREAK|AND)\b", m[2]) or len(m[2]) > 600:
            raise ValueError(tr("人物別の各欄は600文字以内で、AND・BREAKを使わず入力してください", "Limit each field to 600 characters and avoid AND and BREAK."))
        values[i] = m[2].strip()
    if count is None:
        while values and not values[-1]:
            values.pop()
    return values


def texts(common, words, descriptions):
    # Users may paste a PNG prompt with the triggers already present.
    for word in sorted(filter(None, words), key=len, reverse=True):
        common = re.sub(r"(?<!\w)" + re.escape(word) + r"(?!\w)", "", common, flags=re.I)
    common = re.sub(r"(?:,\s*){2,}", ", ", common).strip(" ,\r\n")
    return [", ".join(filter(None, (common, word, desc))) for word, desc in zip(words, descriptions)]


def prepare_regions(cfg, common, encoder, schedule):
    words = cfg["pair"][2::3]
    regions = texts(common, words, cfg["descriptions"])
    hits = []
    actual = []
    for i, text in enumerate(regions):
        line = schedule(text)
        pos = locate(encoder.t5_tokenizer, line, words, encoder.emphasis.name)
        if not pos[i] or any(p for j, p in enumerate(pos) if j != i):
            raise Unroutable(tr("他の人物の識別語が残っています。共通欄や人物別欄から識別語を外してください", "Remove other people's identifiers from the main and individual prompts."))
        actual.append(line)
        hits.append(pos[i])
    cfg.update(regions=actual, local_hits=hits)


def encode(model, cfg):
    from modules.prompt_parser import SdConditioning
    data = model.get_learned_conditioning(SdConditioning(cfg["regions"]))
    if len({tuple(z.shape) for z in data}) != 1:
        raise ValueError(tr("人物別プロンプトの長さを短くしてください", "Shorten the individual prompts."))
    data = torch.stack(data)
    if data.ndim != 4 or data.shape[:2] != (len(cfg["regions"]), 1):
        raise ValueError(tr("人物別テキスト条件の形状を確認できません", "Unexpected individual text conditioning shape."))
    if not cfg.get("spatial") and data.size(2) <= max(map(max, cfg["local_hits"])):
        raise ValueError(tr("人物別プロンプトが長すぎます", "The individual prompt is too long."))
    return data.detach()


def project_local(x, y, parts, hits):
    # Additional K/V rows are independent. Each receives its own text delta only.
    start = x.size(0) - len(hits)
    if start <= 0:
        raise ValueError(tr("人物別の追加条件行がありません", "Missing individual conditioning rows."))
    for item in parts:
        residual(x, y, (item,), start + item[0], None, hits)


def combine(base, local, row, masks):
    if local.shape[:2] != masks.shape or base.shape[1:] != local.shape[1:]:
        raise ValueError(tr("人物別の領域と画像トークンの形が一致しません", "Region and image token shapes differ."))
    shared = base[row]
    out = shared * (1 - masks.sum(0)).clamp_min(0)[:, None]
    for value, mask in zip(local, masks):
        out.addcmul_(value, mask[:, None])
    base[row] = out
    return base


def attend(fn, q, k, v, rest, kw, row, masks):
    if k.size(0) != q.size(0) + len(masks) or k.shape != v.shape:
        raise ValueError(tr("人物別の条件行数が一致しません", "Unexpected number of individual conditioning rows."))
    b = q.size(0)
    shared = fn(q, k[:b], v[:b], *rest, **kw)
    person = fn(q[row:row+1].expand(len(masks), -1, -1, -1), k[b:], v[b:], *rest, **kw)
    return combine(shared, person, row, masks)
