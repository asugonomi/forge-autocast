"""PNG Info round trips via Forge's component bindings. No paths from a PNG are opened."""
from .language import tr
import json
import math
import re

from . import catalog as db, placement
from .prompt import DIRECT, MANUAL, resolve
from .regional import parse_lines

SETTINGS = "AutoCast Settings"
REGIONS = "AutoCast Regions"


def reference_record(precision, rows):
    letters = "".join(chr(65 + r.index) for r in rows)
    label = f"{precision} {letters}"
    for mode in ("style", "cs"):
        selected = "".join(chr(65 + r.index) for r in rows if r.mode == mode)
        if selected:
            label += f" {mode}={selected}"
    if any(r.weight != 1 for r in rows):
        label += " strength=" + "/".join(str(r.weight) for r in rows)
    return label


def reference_settings(params):
    # Original v1 labels such as "bf16 AC" mean character at strength 1.
    value = str(params.get("AutoCast SnapRef", ""))
    match = re.fullmatch(
        r"(bf16|fp8) ([A-D]{1,4})(?: style=(?P<style>[A-D]{1,4}))?"
        r"(?: cs=(?P<cs>[A-D]{1,4}))?(?: strength=(?P<strength>[0-9.e+/\-]{1,100}))?", value)
    if not match or len(set(match[2])) != len(match[2]):
        return None
    # Reject duplicate assignments, including overlap between modes.
    selected = (match["style"] or "") + (match["cs"] or "")
    if len(set(selected)) != len(selected) or set(selected) - set(match[2]):
        return None
    if match["strength"]:
        try:
            weights = list(map(float, match["strength"].split("/")))
        except ValueError:
            return None
        if len(weights) != len(match[2]) or not all(0 < w <= 2 for w in weights):
            return None
    return match


def record(cfg):
    show, step, smooth, debug, observe = cfg["options"]
    options = dict(v=1, step=int(step), smooth=int(smooth), mask=bool(show), debug=bool(debug),
                   observe=bool(observe), faces=bool(cfg["faces"]), refine=bool(cfg.get("refine")),
                   detail=bool(cfg.get("detail")))
    if cfg.get("points"):
        options["points"] = cfg["points"]
    if cfg["mode"] == MANUAL:
        pair = cfg["pair"]
        options["manual"] = [[path.stem, digest, float(power), word]
                             for path, digest, power, word in zip(cfg["paths"], cfg["ids"], pair[1::3], pair[2::3])]
        options["extra"] = cfg["lines"] is not None
    data = {SETTINGS: json.dumps(options, ensure_ascii=False, separators=(",", ":"))}
    if cfg["lines"] is not None and cfg["raw_lines"].strip():
        data[REGIONS] = cfg["raw_lines"]
    return data


def manual_pair(entries, *, registry=None):
    if not isinstance(entries, list) or len(entries) != 2:
        raise ValueError(tr("旧形式のPNGに2人分の情報がありません", "The legacy PNG needs two entries."))
    registered = db.catalog()
    result = []
    for name, sha, strength, word in entries:
        if (not isinstance(name, str) or not re.fullmatch("[0-9a-f]{64}", sha)
                or not isinstance(strength, (float, int)) or not math.isfinite(strength) or not 0 <= strength <= 2
                or not isinstance(word, str) or not word.strip() or len(word) > 300 or re.search(r"[<>\r\n]", word)):
            raise ValueError(tr("旧形式のPNGのLoRA情報を確認してください", "Check the LoRA data in the legacy PNG."))
        candidates = [(key, path) for key, path in registered.items() if path.stem.casefold() == name.casefold()]
        key = next((key for key, path in candidates if path.is_file() and db.digest(path) == sha), None)
        if not key:
            raise ValueError(tr("同じ名前とハッシュのLoRAがありません。各欄にタグを入力してください", "No LoRA matches the original name and hash. Enter the tags manually."))
        if registry is not None:
            # Never substitute a similarly named model or expose a local path.
            path = registered[key]
            key = next((label for label in (path.stem, sha) if not re.search(r"[:<>\r\n]", label)
                        and resolve(label, registry) == path), None)
            if not key:
                raise ValueError(tr("このLoRAの登録名を確認できません。各欄にタグを入力してください", "Could not resolve this LoRA name. Enter its tag manually."))
        result.extend([key, float(strength), word])
    return result


def decode(params, *, editor=False):
    """Map validated metadata to the extension's existing script-argument order."""
    raw = params.get(SETTINGS)
    lines = params.get(REGIONS, "")
    if not raw and not lines:
        return {0: False} if "Steps" in params or "AutoCast" in params else {}
    if not isinstance(lines, str) or len(lines) > 20000:
        raise ValueError(tr("人物別プロンプトが長すぎます", "The individual prompts are too long."))
    if raw:
        if not isinstance(raw, str) or len(raw) > 8192:
            raise ValueError(tr("設定の形式を確認してください", "Invalid settings format."))
        data = json.loads(raw, object_pairs_hook=placement.unique_pairs)
        if not isinstance(data, dict) or type(data.get("v")) is not int or data["v"] != 1:
            raise ValueError(tr("この版で復元できない設定です", "This version cannot restore these settings."))
    else:
        # Earlier builds wrote human-readable lines separated with " / ".
        lines = re.sub(r" / (?=[A-Za-z]\s*[:：])", "\n", lines)
        if lines == "Auto":
            raise ValueError(tr("旧版PNGに人物ごとの入力内容がありません", "The legacy PNG lacks individual prompts."))
        data = {}
    for field in ("mask", "debug", "observe", "faces", "extra", "refine", "detail"):
        if type(data.get(field, False)) is not bool:
            raise ValueError(tr("設定のON/OFFを確認してください", "Check the on/off values in the settings."))
    step, smooth = data.get("step", 2), data.get("smooth", 2)
    if type(step) is not int or type(smooth) is not int or not 1 <= step <= 15 or not 0 <= smooth <= 6:
        raise ValueError(tr("推定ステップか境界の値が範囲外です", "Estimation step or edge smoothing is out of range."))
    manual = "manual" in data
    entries = parse_lines(lines, 2 if manual else None, allow_lora=not manual)
    refs = reference_settings(params)
    if refs and not manual:
        entries.extend([""] * (ord(max(refs[2])) - 64 - len(entries)))
        # A comma stands for an empty tag list. It never becomes a text token,
        # and direct() rejects it unless a matching image is reselected.
        for key in refs[2]:
            i = ord(key) - 65
            entries[i] = entries[i] or ","
        lines = "\n".join(chr(65+i) + ": " + line for i, line in enumerate(entries))
    points = placement.parse(data.get("points", {}), max(1, len(entries)))
    marker_only = points and not placement.item_ids(points)
    if not manual and ((not entries and not marker_only) or not all(entries)):
        raise ValueError(tr("人物別の行が不足しています", "Missing individual prompt rows."))
    result = {0: True, 7: data.get("mask", False), 8: step, 9: smooth, 10: data.get("debug", False),
              11: data.get("observe", False), 12: MANUAL if manual else DIRECT,
              13: manual and data.get("extra", False), 14: lines, 15: data.get("faces", False),
              16: data.get("refine", False), 17: data.get("detail", False),
              18: bool(points), 19: json.dumps(points, separators=(",", ":")) if points else ""}
    if manual and editor:
        import networks
        pair = manual_pair(data["manual"], registry=networks)
        text = []
        for i, label in enumerate("AB"):
            key, power, word = pair[3*i:3*i+3]
            extra = entries[i] if result[13] else ""
            weight = int(power) if power.is_integer() else power
            body = ", ".join(filter(None, (f"<lora:{key}:{weight}>", word.strip(), extra)))
            text.append(f"{label}: {body}")
        result[12], result[13], result[14] = DIRECT, False, "\n".join(text)
        parse_lines(result[14], allow_lora=True)
    elif manual:
        result.update(enumerate(manual_pair(data["manual"]), 1))
    return result


def bind(controls, warn):
    import gradio as gr
    def field(index):
        def read(params):
            # Forge supplies the same dict to each component in this paste only.
            if "_aac_values" not in params:
                try:
                    params["_aac_values"] = decode(params, editor=True)
                except (ValueError, TypeError, RecursionError, OSError) as exc:
                    warn(tr("AutoCastの復元を中止しました。入力情報を確認してください。 ", "Could not restore AutoCast. Check the input. ") + str(exc)[:150])
                    params["_aac_values"] = {0: False}
            values = params["_aac_values"]
            if not isinstance(values, dict) or index not in values:
                return gr.skip()
            return gr.update(value=values[index])
        return read
    return [(control, field(i)) for i, control in enumerate(controls) if i not in (1, 2, 3, 4, 5, 6, 12, 13)]
