"""Resolve actual Forge network entries and form the job's routing plan."""
from .language import tr
import math
import re
from pathlib import Path

from safetensors import SafetensorError

from . import catalog as db

DIRECT = "人物別入力"
MANUAL = "手動指定"
TAG = re.compile(r"<(?:lora|lyco):([^:<>]+)((?::[^<>]*)?)>", re.I)


def multiplier(tail):
    values, named = [], {}
    for arg in tail.split(":")[1:]:
        key, sep, value = arg.partition("=")
        if sep:
            named[key] = value
        else:
            values.append(arg)
    if len(values)>2 or set(named)-{"unet","te"} or "@" in tail:
        return None
    value = named.get("unet", values[1] if len(values)>1 else named.get("te", values[0] if values else "1"))
    try:
        power = float(value)
        return power if math.isfinite(power) else None
    except ValueError:
        return None


def resolve(name, registry):
    files = registry.available_networks
    forbidden = registry.forbidden_network_aliases
    if name.casefold() in forbidden:
        entry = files.get(name)
    else:
        entry = registry.available_network_aliases.get(name) or files.get(name)
    if entry is None and re.fullmatch(r"[A-Fa-f0-9]{8,64}", name):
        matches = {n.filename:n for n in list(files.values())
                   if (getattr(n, "hash", "") or getattr(n, "shorthash", "") or "").casefold().startswith(name.casefold())}
        if len(matches)==1:
            entry = next(iter(matches.values()))
    if not entry:
        return None
    path = Path(entry.filename)
    return path if path.suffix.lower()==".safetensors" else None


def direct(lines, registry=None, *, placed=False):
    """Only a tag in an explicit A/B/... line can create a regional adapter."""
    if len(lines) < (1 if placed else 2):
        return None
    fields, networks_info, paths, ids = [], [], [], []
    for i, line in enumerate(lines):
        label = chr(65+i)
        matches = list(TAG.finditer(line))
        if len(matches) > 1:
            raise ValueError(tr(f"{label} のLoRAは1本だけ指定してください", f"Use at most one LoRA in {label}."))
        rest = TAG.sub("", line)
        if "<" in rest or ">" in rest:
            raise ValueError(tr(f"{label} のタグは <lora:名前:強度> の形式で入力してください", f"Enter the tag in {label} as <lora:name:strength>."))
        parts = [tag.strip() for tag in rest.split(",") if tag.strip()]
        match = matches[0] if matches else None
        name, power, path, identity = label, 0., None, "text-" + label
        if match:
            name = match[1].strip()
            power = multiplier(match[2])
            if power is None:
                raise ValueError(tr(f"{label} のLoRA強度は固定の数値で指定してください", f"Use a fixed number for the LoRA strength in {label}."))
            if registry is None:
                import networks as registry
            path = resolve(name, registry)
            if not path or not path.is_file():
                raise ValueError(tr(f"{label} のLoRA「{name}」が未登録か別名が曖昧です。ファイル名を確認してください", f"Unknown or ambiguous LoRA {name} in {label}. Check the file name."))
            identity = db.digest(path)
            if identity in ids:
                raise ValueError(tr(f"{label} と {chr(65+ids.index(identity))} に同じLoRAがあります", f"{label} and {chr(65+ids.index(identity))} use the same LoRA."))
            if not parts:
                # Only an explicitly entered, otherwise empty tag can request a
                # local trigger. Never infer LoRA types or choose among candidates.
                try:
                    trigger, _ = db.lookup(path)
                except (OSError, SafetensorError) as exc:
                    raise ValueError(tr(f"{label} のLoRAファイルを読み込めません", f"Cannot read the LoRA file in {label}.")) from exc
                if (not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 300
                        or re.search(r"[,<>\r\n]|\b(?:AND|BREAK)\b", trigger)):
                    trigger = ""
                if trigger:
                    parts = [trigger.strip()]
        if not parts and not match:
            raise ValueError(tr(f"{label} に識別語か特徴を入力してください。空の欄は削除できます", f"Add a name or trait to {label}, or remove the empty field."))
        fields.append(parts)
        networks_info.append((name, power))
        paths.append(path)
        ids.append(identity)

    pair, descriptions = [], []
    for i, ((name, power), parts) in enumerate(zip(networks_info, fields)):
        others = {tag.casefold() for j, group in enumerate(fields) if j != i for tag in group}
        word = next((tag for tag in parts if tag.casefold() not in others), "")
        if not word and not any(paths):
            raise ValueError(tr(f"{chr(65+i)} に他の人物と異なる識別語か特徴を指定してください", f"Give {chr(65+i)} a distinct name or trait."))
        pair.extend((name, power, word))
        descriptions.append(", ".join(tag for tag in parts if tag.casefold() != word.casefold()))
    return pair, paths, ids, descriptions
