"""Pass the positive condition for one person to a separate ADetailer face crop."""
from .language import tr
from copy import copy
import inspect
import json
import re

from PIL import Image
import torch

from . import catalog as db, placement
from .prompt import resolve
from .regional import texts


def enable(p, cfg, warn):
    script = next((s for s in p.scripts.ordered_scripts("postprocess_image")
                   if s.title().casefold() == "adetailer"), None)
    if script is None:
        # The integration is enabled by default, ADetailer itself is optional.
        return
    args = p.script_args[script.args_from:script.args_to]
    if not args or not args[0]:
        return
    hooks = {"get_i2i_p": ("p", "args", "image"), "pred_preprocessing": ("p", "pred", "args")}
    if not all(callable(getattr(script, name, None)) and
               tuple(inspect.signature(getattr(script, name)).parameters) == fields
               for name, fields in hooks.items()):
        warn(tr("このADetailerの補正方法に未対応のため、通常の顔補正を使います", "Unsupported ADetailer interface. Using standard face correction."))
        return
    common = {k: cfg[k] for k in ("pair", "paths", "ids", "descriptions")}
    p._aac_detail = dict(common, script=script, output=cfg.setdefault("output", {}),
                         debug=cfg["options"][3], events=[], items=placement.item_ids(cfg.get("points", {})))


def match(layout, masks):
    """Require a clear winner inside a mask and a single face per region."""
    n, height, width = layout.shape
    matches = [None]*len(masks)
    candidates = {}
    scores, cells = [], []
    for j, mask in enumerate(masks):
        if not isinstance(mask, Image.Image):
            raise ValueError(tr("顔マスクを取得できません", "Could not read the face mask."))
        small = mask.convert("L").resize((width, height), Image.Resampling.BOX)
        weights = torch.frombuffer(bytearray(small.tobytes()), dtype=torch.uint8).float()
        cells.append(weights.reshape(height, width))
        support = (layout.reshape(n, -1) @ weights) / weights.sum().clamp_min(1)
        scores.append([round(s, 4) for s in support.tolist()])
        leaders, indices = support.topk(min(n, 2))
        first, second = leaders[0], leaders[1] if n > 1 else 0.
        if first >= .38 and first - second >= .18:
            candidates.setdefault(int(indices[0]), []).append(j)
    leftovers = []
    for person, indices in candidates.items():
        if len(indices) == 1:
            matches[indices[0]] = person
            continue
        if n == 1:
            continue
        # An upper face can overlap another person's head region. Keep only
        # an unambiguous winner, and do not fill empty slots by elimination.
        ranked = sorted(indices, key=lambda j: scores[j][person], reverse=True)
        best, other = ranked[:2]
        if scores[best][person] >= .82 and scores[best][person] - scores[other][person] >= .18:
            matches[best] = person
            leftovers += ranked[1:]

    redirects = {}
    for j in leftovers:
        # A second candidate must already cover part of this face and
        # dominate the adjoining chin/shoulder area below it.
        second = sorted(range(n), key=scores[j].__getitem__, reverse=True)[1]
        if second in matches or scores[j][second] < .18:
            continue
        mask = masks[j]
        _, top, _, bottom = mask.getbbox()
        offset = max(1, round(.58*(bottom-top)*height/mask.height))
        weights = cells[j]
        shifted = weights[:-offset]
        if shifted.sum() < .80*weights.sum():
            continue
        support = (layout[second, offset:]*shifted).sum() / shifted.sum().clamp_min(1)
        if support >= .70:
            redirects.setdefault(second, []).append(j)
    for person, indices in redirects.items():
        if len(indices) == 1:
            matches[indices[0]] = person
    return matches, scores


def selected_tag(state, i):
    path = state["paths"][i]
    strength = state["pair"][3*i+1]
    if path is None or not strength:
        return ""
    import networks
    for name in (state["pair"][3*i], path.stem):
        if re.search(r"[<>\r\n:]", name):
            continue
        registered = resolve(name, networks)
        if registered and db.digest(registered) == state["ids"][i]:
            return f"<lora:{name}:{strength:g}>"
    raise ValueError(tr("顔補正用のLoRA名を確認できません", "Could not resolve the LoRA name for face correction."))


def positive(state, prompt, index):
    if not isinstance(prompt, str):
        raise ValueError(tr("顔補正用のプロンプトが複数あります", "Expected one face correction prompt."))
    words = state["pair"][2::3]
    clean = db.strip_selected(prompt, state["paths"], state["ids"], lambda _: None)
    line = texts(clean, words, state["descriptions"] or [""]*len(words))[index]
    tag = selected_tag(state, index)
    return " ".join(filter(None, (line, tag)))


def compatible(options):
    name = str(getattr(options, "ad_model", "")).lower()
    return (re.search(r"(?:^|[^a-z]|anime|anzhc)face(?:[^a-z]|$)", name) is not None and "eyes_only" not in name
            and getattr(options, "ad_mask_merge_invert", None) == "None"
            and not getattr(options, "ad_use_checkpoint", False))


def decorate(instance, state):
    # Work on the job's copy. The detector provides the full list first,
    # then makes individual inpaint requests with the actual masks.
    create = instance.get_i2i_p
    detect = instance.pred_preprocessing
    layout = state["output"]["layout"]
    batch = {}

    def masks(p, pred, args):
        result = detect(p, pred, args)
        batch.clear()
        if not compatible(args) or not isinstance(result, (list, tuple)) or not result:
            return result
        try:
            order, scores = match(layout, result)
            for mask, index, score in zip(result, order, scores):
                box = mask.getbbox()
                if box is not None:
                    batch[box] = (index, score) if box not in batch else (None, [])
        except (ValueError, TypeError, AttributeError) as exc:
            print(tr("[AutoCast] 顔マスクの照合を省略", "[AutoCast] Skipped face mask matching"), exc)
        return result

    def child(p, args, image):
        template = create(p, args, image)
        runner = template.scripts
        if not compatible(args) or runner is None:
            return template

        def before(job):
            # ADetailer reuses one inpaint job for every detected mask.
            # Keep the private runner installed for the entire crop loop.
            mask = job.image_mask
            box = mask.getbbox() if isinstance(mask, Image.Image) else None
            index, score = batch.get(box, (None, []))
            entry = dict(box=box, scores=score, person=None)
            if index is not None and index not in state.get("items", ()) and not job.disable_extra_networks:
                try:
                    prompt = job.prompt
                    common = getattr(p, "all_prompts", None)
                    if common and isinstance(prompt, str) and common[0] and common[0] not in prompt:
                        prompt = ", ".join(filter(None, (common[0], prompt)))
                    job.prompt = positive(state, prompt, index)
                    entry.update(person=chr(65+index))
                except (ValueError, OSError) as exc:
                    print(tr("[AutoCast] 通常の顔補正を使用", "[AutoCast] Using standard face correction"), exc)
            state["events"].append(entry)
            return runner.before_process(job)

        local = copy(runner)
        local.before_process = before
        template.scripts = local
        return template

    instance.get_i2i_p = child
    instance.pred_preprocessing = masks


def attach(p, state, warn):
    if "layout" not in state["output"] or not state["paths"]:
        return
    runner = p.scripts
    script = state["script"]
    instance = copy(script)
    decorate(instance, state)
    local = copy(runner)
    process_image = local.postprocess_image

    def ordered(name):
        return [instance if s is script and name == "postprocess_image" else s
                for s in runner.ordered_scripts(name)]

    def dispatch(parent, pp):
        # Restore immediately, even if a later callback fails. The shared
        # runner and shared ADetailer script never have methods replaced.
        parent.scripts = runner
        del local.postprocess_image
        try:
            return process_image(parent, pp)
        finally:
            events = state["events"]
            if events:
                parent.extra_generation_params["AutoCast ADetailer"] = " / ".join(
                    e["person"] or "-" for e in events)
                if any(not e["person"] for e in events):
                    warn(tr("人物を区別できなかった顔にはADetailerの元の指定を使いました", "Unmatched faces used the original ADetailer prompt."))
            if state["debug"]:
                db.LOCAL.mkdir(exist_ok=True)
                (db.LOCAL/"ad.json").write_text(json.dumps(events, indent=2), encoding="utf8")

    local.ordered_scripts = ordered
    local.postprocess_image = dispatch
    p.scripts = local
