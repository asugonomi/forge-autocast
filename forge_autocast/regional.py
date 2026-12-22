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
        # A person is a single condition. Preserve network names verbatim.
        value = re.sub(r"<[^<>]*>|\b(?:AND|BREAK)\b",
                       lambda token: token[0] if token[0].startswith("<") else ",", m[2])
        if value != m[2]:
            value = re.sub(r"(?:\s*,\s*)+", ", ", value).strip(", ")
            if not value:
                raise ValueError(tr(f"{m[1]} に人物の特徴を入力してください", f"Add a trait to {m[1]}."))
        values[i] = value.strip()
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


def alternate(pair, descriptions, encoder):
    """On collision prefer tags with an active token exclusive to one field."""
    words = pair[2::3]
    if not all(words):
        return None
    tokenizer = encoder.t5_tokenizer
    emphasis = encoder.emphasis.name

    def active(text):
        seq = tokenizer.tokenize_with_weights(text, disable_weights=emphasis == "None")[0]
        return {v for v, weight, *_ in seq if v not in (tokenizer.end_token, tokenizer.pad_token)
                and (emphasis == "Ignore" or weight > 0)}

    rows = [active(line) for line in texts("", words, descriptions)]
    replacement = list(pair)
    remaining = []
    for i, (word, desc) in enumerate(zip(words, descriptions)):
        exclusive = rows[i].difference(*rows[:i], *rows[i+1:])
        if not exclusive:
            return None
        tags = [word, *filter(None, map(str.strip, desc.split(",")))]
        for j, tag in enumerate(tags):
            if active(tag) & exclusive:
                replacement[3*i+2] = tags.pop(j)
                remaining.append(", ".join(tags))
                break
        else:
            return None
    if replacement != pair:
        return replacement, remaining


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


def pad_tokens(x, length):
    # K/V projection needs a rectangular batch. Attention only sees the original rows.
    if length == x.size(-2):
        return x
    return torch.nn.functional.pad(x, (0, 0, 0, length - x.size(-2)))


def encode(model, cfg):
    from modules.prompt_parser import SdConditioning
    data = model.get_learned_conditioning(SdConditioning(cfg["regions"]))
    data = list(data)
    if (not data or len(data) != len(cfg["regions"]) or any(z.ndim != 3 or z.size(0) != 1 for z in data)
            or len({z.size(-1) for z in data}) != 1):
        raise ValueError(tr("人物別テキスト条件の形状を確認できません", "Unexpected individual text conditioning shape."))
    lengths = tuple(z.size(1) for z in data)
    if not cfg.get("spatial") and any(max(indices) >= n for indices, n in zip(cfg["local_hits"], lengths)):
        raise ValueError(tr("人物別の識別語がT5列の範囲外です", "Identifier outside the individual T5 sequence."))
    cfg["region_lengths"] = lengths
    data = torch.stack([pad_tokens(z, max(lengths)) for z in data])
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


def attend(fn, q, k, v, rest, kw, row, masks, shared_length=None, lengths=None):
    if k.size(0) != q.size(0) + len(masks) or k.shape != v.shape:
        raise ValueError(tr("人物別の条件行数が一致しません", "Unexpected number of individual conditioning rows."))
    b = q.size(0)
    shared = fn(q, k[:b, :, :shared_length], v[:b, :, :shared_length], *rest, **kw)
    if not lengths or all(n == k.size(2) for n in lengths):
        person = fn(q[row:row+1].expand(len(masks), -1, -1, -1), k[b:], v[b:], *rest, **kw)
    else:
        person = torch.cat([
            fn(q[row:row+1], k[j:j+1, :, :n], v[j:j+1, :, :n], *rest, **kw)
            for j, n in enumerate(lengths, b)
        ])
    return combine(shared, person, row, masks)
