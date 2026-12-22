"""Local metadata and host network name resolution. No downloads."""
from .language import tr
import hashlib
import json
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

from safetensors import safe_open

LOCAL = Path(__file__).resolve().parents[1] / "local"
LOCK = threading.RLock()
STATE = LOCAL / "settings.json"


def read(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        return obj if isinstance(obj, dict) else {}
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as exc:
        if path == STATE:
            raise ValueError(tr("AutoCast の local/settings.json を確認してください", "Check AutoCast local/settings.json.")) from exc
        return {}


def save(pair, ids):
    with LOCK:
        obj = read(STATE)
        obj["pair"] = pair
        for sha, word in zip(ids, pair[2::3]):
            if sha and word:
                obj.setdefault("words", {})[sha] = word
        commit(obj)


def commit(obj):
    LOCAL.mkdir(exist_ok=True)
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, STATE)


@lru_cache(maxsize=256)
def _digest(path, size, modified, inode):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(path):
    st = path.stat()
    return _digest(path, st.st_size, st.st_mtime_ns, st.st_ino)


def catalog(refresh=False):
    import networks
    from modules import shared
    if refresh:
        networks.list_available_networks()
    roots = [Path(d).resolve() for d in [shared.cmd_opts.lora_dir, *shared.cmd_opts.lora_dirs]]
    files = {}
    for item in list(networks.available_networks.values()):
        path = Path(item.filename)
        if path.suffix.lower() != ".safetensors":
            continue
        for n, root in enumerate(roots):
            if path.is_relative_to(root):
                files[("" if not n else f"@{n}/") + path.relative_to(root).as_posix()] = path
                break
        else:
            # Forge may return a junction path rather than its resolved path.
            for n, raw in enumerate([shared.cmd_opts.lora_dir, *shared.cmd_opts.lora_dirs]):
                if path.is_relative_to(raw):
                    files[("" if not n else f"@{n}/") + path.relative_to(raw).as_posix()] = path
                    break
    return files


def card_trigger(name: str):
    """Only resolve registered network names, never user-supplied paths."""
    import networks
    item = networks.available_networks.get(name)
    if not item:
        return ""
    path = Path(item.filename)
    def clean(value):
        if isinstance(value, list):
            value = ", ".join(x for x in value if isinstance(x, str))
        if not isinstance(value, str) or len(value) > 500 or "<" in value or ">" in value:
            return ""
        return " ".join(value.split()).strip(", ")

    for suffix in (".json", ".civitai.info", ".info", ".safetensors.json"):
        data = read(path.with_suffix(suffix))
        for key in ("activation text", "activation_text", "trigger", "trainedWords"):
            value = clean(data.get(key))
            if value:
                return value
    meta = getattr(item, "metadata", None) or {}
    for key in ("ss_trigger_words", "trigger_word", "trigger", "modelspec.trigger_phrase"):
        value = clean(meta.get(key))
        if value:
            return value
    return ""


def lookup(path):
    sha = digest(path)
    word = read(STATE).get("words", {}).get(sha)
    if word:
        return word, tr("保存済み", "Saved")
    for suffix in (".json", ".civitai.info", ".info", ".safetensors.json"):
        data = read(path.with_suffix(suffix))
        for key in ("activation text", "activation_text", "trigger", "trainedWords"):
            value = data.get(key)
            if isinstance(value, list):
                if len(value) > 1:
                    return "", tr("候補から入力してください ", "Choose an identifier from ") + " / ".join(map(str, value[:4]))[:160]
                value = next(iter(value), "")
            if isinstance(value, str) and value.strip():
                return value.strip(), tr("付随情報", "Sidecar")
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
    for key in ("ss_trigger_words", "trigger_word", "trigger", "modelspec.trigger_phrase"):
        if meta.get(key):
            return meta[key].strip(), tr("メタデータ", "Metadata")
    try:
        from collections import Counter
        tags = Counter()
        for group in json.loads(meta.get("ss_tag_frequency", "{}")).values():
            tags.update(group)
        if tags:
            return "", tr("頻出語の候補 ", "Frequent tags: ") + " / ".join(k for k, _ in tags.most_common(5))[:160]
    except (ValueError, AttributeError, TypeError):
        pass
    return "", tr("識別語を入力してください", "Enter an identifier.")


def pair_info(pair, remember=True):
    files = catalog()
    pair = list(pair)
    paths, ids = [], []
    for i, label in [(0, "A"), (3, "B")]:
        path = files.get(pair[i])
        if not path or not path.is_file():
            raise ValueError(tr(f"{label} のLoRAを選択し直してください", f"Select the LoRA for {label} again."))
        if not 0 <= float(pair[i+1]) <= 2:
            raise ValueError(tr("強度は0〜2で指定してください", "Set strength between 0 and 2."))
        word = (pair[i+2] or "").strip() or lookup(path)[0]
        if not word or len(word) > 300 or re.search(r"[<>\n\r]|\b(?:BREAK|AND)\b", word):
            raise ValueError(tr(f"{label} の識別語を短い通常の語句で入力してください", f"Enter a short, plain identifier for {label}."))
        pair[i+2] = word
        ids.append(digest(path))
        paths.append(path)
    if ids[0] == ids[1]:
        raise ValueError(tr("AとBが同一のLoRAです", "A and B use the same LoRA."))
    if pair[2].casefold() == pair[5].casefold():
        raise ValueError(tr("AとBに異なる識別語が必要です", "Use different identifiers for A and B."))
    if remember:
        save(pair, ids)
    return pair, paths, ids


def strip_selected(text, paths, ids, notify):
    if not re.search(r"<(?:lora|lyco):", text, re.I):
        return text
    import networks
    aliases = {}
    for entry in list(networks.available_networks.values()):
        for key in (entry.name, entry.alias, getattr(entry, "shorthash", None)):
            if key:
                aliases.setdefault(key.casefold(), set()).add(Path(entry.filename))
    def replace(match):
        name = match[1].strip().casefold()
        hits = aliases.get(name, set()).copy()
        if re.fullmatch("[a-f0-9]{8,64}", name):
            hits.update(p for p, h in zip(paths, ids) if h.startswith(name))
        selected = [p for p in hits if p in paths or (p.is_file() and digest(p) in ids)]
        if selected:
            if len(selected) != len(hits) or len({digest(p) for p in selected}) > 1:
                raise ValueError(tr("LoRAの別名が重複しています。共通欄の該当タグを外してください", "Ambiguous LoRA alias. Remove its tag from the main prompt."))
            notify(tr("共通欄の重複LoRAを除外し、AutoCastの強度を使用します", "Removed a duplicate LoRA from the main prompt. Using the AutoCast strength."))
            return ""
        return match[0]
    return re.sub(r"<(?:lora|lyco):([^:>]+)(?::[^>]*)?>", replace, text, flags=re.I)
