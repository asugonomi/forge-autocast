import re
from functools import wraps

import gradio as gr
from modules import scripts, prompt_parser, shared, script_callbacks
from forge_autocast.language import tr, language

from forge_autocast import catalog as db
from forge_autocast.engine import Session
from forge_autocast import regional, infotext, placement
from forge_autocast.prompt import DIRECT, MANUAL, direct
from forge_autocast.routing import Unroutable, locate


def register_settings():
    shared.opts.add_option("forge_autocast_language", shared.OptionInfo(
        "日本語", "Language / 言語", gr.Radio, {"choices": ["日本語", "English"]},
        section=("forge_autocast", "Forge AutoCast"),
    ).needs_reload_ui())


script_callbacks.on_ui_settings(register_settings)


def register_trigger_route(_demo, app):
    route = "/forge-autocast/trigger"
    if not any(getattr(r, "path", None) == route for r in app.routes):
        app.add_api_route(route, db.card_trigger, methods=["GET"])


script_callbacks.on_app_started(register_trigger_route)


def warn(message):
    print("[AutoCast]", message)
    gr.Warning(message)


def last_mask():
    from PIL import Image
    path = db.LOCAL/"mask.png"
    if not path.is_file():
        warn(tr("マスクの記録を有効にして一度生成してください", "Enable mask recording and generate an image first."))
        return gr.update(visible=False, value=None)
    with Image.open(path) as image:
        return gr.update(visible=True, value=image.copy())


def scheduled(prompt, steps):
    _, texts, _ = prompt_parser.get_multicond_prompt_list([prompt])
    schedules = prompt_parser.get_learned_conditioning_prompt_schedules(texts, steps)
    if len(schedules) != 1 or len(schedules[0]) != 1:
        raise ValueError(tr("AutoCast はAND・途中切替のある条件には未対応です", "AutoCast does not support AND or scheduled prompt changes."))
    return schedules[0][0][1]


def prepare(p, args):
    source = p.prompts[0]
    mode = args[11] if len(args) > 11 else DIRECT
    text = (args[13] or "") if len(args) > 13 else ""
    use_points = len(args) > 17 and args[17] is True
    raw = args[18] if use_points and len(args) > 18 else ""
    refs = None
    indices = set()
    if len(args) > 19 and args[19] not in ("", None, "reset"):
        from forge_autocast.references import decode
        precision, rows = decode(args[19])
        if rows:
            if mode != DIRECT or args[10]:
                raise ValueError(tr("人物別入力を選び、観測のみをオフにしてください",
                                    "Use individual prompts and turn off observe-only."))
            refs = (precision, rows)
            indices = {r.index for r in rows}
    if mode == DIRECT:
        lines = regional.parse_lines(text, allow_lora=True)
        if refs:
            lines.extend([""] * (max(indices)+1-len(lines)))
        points = placement.parse(raw, max(1, len(lines)))
        if not lines and points and not placement.item_ids(points):
            # A lone marker can steer the subject described in the main prompt.
            lines = [""]
        if refs:
            if len(lines) > 4 or (len(lines) > 1 and len(points) != len(lines)) or placement.item_ids(points):
                raise ValueError(tr("画像参照は1〜4人用です。2人以上では全員の位置を指定し、物体を外してください",
                                    "Use 1–4 people and no objects. With multiple people, place every marker."))
            p.extra_generation_params["AutoCast SnapRef"] = infotext.reference_record(precision, rows)
        plan = direct(lines, placed=bool(points), referenced=indices)
        if plan is None:
            return None
        pair, paths, ids, descriptions = plan
    elif mode == MANUAL:
        pair, paths, ids = db.pair_info(args[:6], remember=False)
        descriptions = regional.parse_lines(text, len(ids)) if len(args) > 12 and args[12] else None
        lines = descriptions
        points = placement.parse(raw, len(ids))
        if points and descriptions is None:
            descriptions = [""] * len(ids)
    else:
        raise ValueError(tr("AutoCastのAPI引数12を確認してください。通常は「人物別入力」を指定します", "Check AutoCast API argument 12. Use the default per-person input mode."))
    cleaned = source
    if any(paths):
        cleaned = db.strip_selected(source, paths, ids, warn)
        if shared.opts.sd_lora not in ("None", None, ""):
            default = f"<lora:{shared.opts.sd_lora}>"
            if db.strip_selected(default, paths, ids, lambda _: None) != default:
                raise ValueError(tr("Forgeの既定LoRAが人物別のLoRAと重複しています。既定LoRAを外してください", "Remove the default Forge LoRA. It is already assigned to a person."))
    if p.batch_size != 1 or p.n_iter != 1 or getattr(p, "refiner_checkpoint", None) not in (None, "", "None", "none"):
        raise ValueError(tr("AutoCast はバッチ1・1回・Refiner無効で使用してください", "Set batch size and count to 1 and turn off the refiner."))
    engine = getattr(p.sd_model, "text_processing_engine_qwen", None)
    model = p.sd_model.forge_objects.unet.model.diffusion_model
    if not hasattr(engine, "t5_tokenizer") or len(getattr(model, "blocks", [])) not in (28,40) or not hasattr(model.blocks[0], "cross_attn"):
        raise ValueError(tr("AutoCast はAnima 28・40ブロック専用です", "AutoCast supports 28- and 40-block Anima models only."))
    if getattr(p.sd_model, "ref_latents", None) and shared.opts.anima_do_reference:
        raise ValueError(tr("参照画像を外してください", "Remove the reference image."))
    options = args[6:11]
    if len(options) != 5 or not 1 <= int(options[1]) < p.steps or not 0 <= int(options[2]) <= 6:
        raise ValueError(tr("AutoCast の推定ステップを生成ステップ数未満にしてください", "Set the estimation step below the total number of sampling steps."))
    if options[-1]:
        descriptions = None
    faces = len(args) > 14 and bool(args[14]) and not options[-1]
    people = len(ids) - len(placement.item_ids(points))
    if faces and people < 2:
        warn(tr("顔位置での再生成は人物が2人以上のときだけ実行します", "Face-guided regeneration requires at least two people."))
        faces = False
    if refs and faces:
        raise ValueError(tr("画像参照時は顔位置での再生成をオフにしてください",
                            "Turn off face-guided regeneration when using image references."))
    if faces and people > 4:
        raise ValueError(tr("顔位置での再生成は2〜4人で使用してください", "Use face-guided regeneration with two to four people."))
    if p.enable_hr:
        from forge_autocast import hires
        hires.prepare(p, source, cleaned, paths, ids, warn)
    p.prompts = [cleaned]
    detail = len(args) > 16 and args[16] is True
    return dict(refs=refs, refine=bool(len(args) > 15 and args[15]), detail=detail and bool(people), lines=lines,
                points=points,
                raw_lines=text, mode=mode, pair=pair, paths=paths, ids=ids, model=model,
                faces=faces, options=options, cleaned=cleaned, descriptions=descriptions)


def plan_prompt(p, cfg, before, steps, check_count=True):
    pair = cfg["pair"]
    words = pair[2::3]
    engine = p.sd_model.text_processing_engine_qwen
    prompt = before
    if any(cfg["paths"]) and db.strip_selected(prompt, cfg["paths"], cfg["ids"], warn) != prompt:
        raise ValueError(tr("他の拡張が選択済みLoRAを再追加しました", "Another extension added a selected LoRA back to the main prompt."))
    counts = re.findall(r"\b(\d+)(?:girls?|boys?|persons?|people)\b", prompt, re.I)
    people = len(words) - len(placement.item_ids(cfg.get("points", {})))
    if check_count and ((people != 1 and re.search(r"\bsolo\b", prompt, re.I))
                        or (counts and sum(map(int, counts)) != people)):
        warn(tr(f"人物は{people}人です。人数指定を確認してください", f"Check the person count in your main prompt. AutoCast has {people} people."))
    # One unplaced subject owns the full canvas. Avoid multi-person
    # token matching, including when the only input is a marker.
    single = len(words) == 1
    match_tokens = not cfg.get("refs") and (not single or bool(cfg.get("points") and words[0]))
    if match_tokens:
        try:
            return token_prompt(cfg, before, engine, steps)
        except Unroutable:
            if cfg["descriptions"] is None and not cfg["options"][-1]:
                raise

    descriptions = cfg["descriptions"]
    candidate = regional.alternate(pair, descriptions, engine) if descriptions and match_tokens else None
    if candidate:
        # Validate again with the scheduled common prompt before committing changes.
        retry = dict(cfg, pair=candidate[0], descriptions=candidate[1])
        try:
            result = token_prompt(retry, before, engine, steps)
        except Unroutable:
            pass
        else:
            cfg.update(retry)
            return result

    has_local = not single or any(words) or any(descriptions or ()) or any(cfg["paths"])
    regions = regional.texts(before, words, descriptions) if descriptions and has_local else []
    cfg.update(spatial=True, hits=[], local_hits=[], prompt=before,
               regions=[scheduled(text, steps) for text in regions])
    if not cfg.get("hires"):
        if not cfg.get("refs") and not single:
            print(tr("[AutoCast] 固有の識別語がないため位置と入力順で分離します", "[AutoCast] No distinct tokens. Using placement and field order."))
        p.extra_generation_params["AutoCast Routing"] = "spatial"
    return [before]


def token_prompt(cfg, before, engine, steps):
    words = cfg["pair"][2::3]
    def positions(text):
        return locate(engine.t5_tokenizer, scheduled(text, steps), words, engine.emphasis.name)
    prompt = before
    added = []
    for word, hit in zip(words, positions(prompt)):
        if hit is None:
            added.append(word)
    if added:
        prompt = ", ".join(filter(None, [prompt.rstrip(" ,"), *added]))
    hits = positions(prompt)
    if not all(hits):
        raise Unroutable(tr("識別語がT5列で見つかりません。括弧や重みを確認してください", "Could not locate the identifier in the T5 tokens. Check parentheses and weights."))
    if cfg["descriptions"] is not None:
        regional.prepare_regions(cfg, before, engine, lambda text: scheduled(text, steps))
    cfg.update(hits=hits, prompt=prompt)
    return [prompt]


def finalize(p, cfg):
    pair = cfg["pair"]
    before = p.prompts[0]
    p.prompts = plan_prompt(p, cfg, before, p.steps)
    if p.enable_hr:
        hr = {k:cfg[k] for k in ("paths", "ids", "pair", "model", "options", "descriptions")}
        hr.update(refs=cfg.get("refs"), hires=True, points=cfg["points"], output=cfg.setdefault("output", {}))
        p.hr_prompts = plan_prompt(p, hr, p.hr_prompts[0], p.hr_second_pass_steps or p.steps, False)
        cfg["second_pass"] = hr
    # Regional LoRAs stay in AutoCast Regions, never in the global prompt.
    recorded = cfg["cleaned"]
    if cfg["parsed"] == before:
        p.all_prompts = [recorded]
    else:
        tags = re.findall(r"<\w+:[^>]+>", recorded)
        p.all_prompts = [" ".join([before, *tags])]
    p.extra_generation_params.update(infotext.record(cfg))
    if cfg["mode"] == MANUAL:
        db.save(pair, cfg["ids"])
    p.extra_generation_params["AutoCast"] = " / ".join(
        (f"{path.stem} {sha[:10]} x{strength}" if path is not None else sha)
        for path, sha, strength in zip(cfg["paths"], cfg["ids"], pair[1::3])
    ) + (tr(" (観測のみ)", " (observe only)") if cfg["options"][-1] else "")


def once(obj, name, action):
    # The host catches exceptions inside Script callbacks. Run validation at
    # the following per-job call boundary, outside that catch.
    original = getattr(obj, name)
    saved = vars(obj).get(name)
    @wraps(original)
    def call(*args, **kwargs):
        if saved is None:
            delattr(obj, name)
        else:
            setattr(obj, name, saved)
        try:
            return action(original, *args, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"AutoCast | {exc}") from exc
    setattr(obj, name, call)


class ForgeAutoCast(scripts.Script):
    NAME = "Forge AutoCast"
    create_group = False
    slot = None

    def title(self):
        return self.NAME

    def show(self, is_img2img):
        if is_img2img:
            return False
        if not getattr(self, "_registered", False):
            self.on_before_component(self.insert, elem_id="txt2img_neg_prompt_row")
            self._registered = True
        return scripts.AlwaysVisible

    def insert(self, _):
        if self.slot is None:
            self.slot = gr.Column(elem_id="aac_slot", min_width=0)

    def ui(self, is_img2img):
        if is_img2img:
            return []
        fallback = self.slot is None
        if fallback:
            self.slot = gr.Column(elem_id="aac_slot", min_width=0)
        with self.slot:
            if fallback:
                gr.Markdown(tr("プロンプト行が見つからないため拡張欄に表示しています。", "The prompt row was not found. AutoCast is shown in the extensions area."))
            with gr.Row(elem_id="aac_header"):
                enabled = gr.Checkbox(value=False, label=tr("有効", "Enable"), elem_id="aac_enable", min_width=70, scale=0)
                with gr.Accordion(self.NAME, open=False, elem_id="aac_panel"):
                    # Retain the positional API used by existing clients without
                    # rendering the previous selectors or enumerating all LoRAs.
                    pair = [control for _ in range(2) for control in (
                        gr.Textbox(value="", visible=False),
                        gr.Number(value=1., visible=False),
                        gr.Textbox(value="", visible=False),
                    )]
                    mode = gr.Textbox(value=DIRECT, visible=False)
                    regions = gr.Checkbox(value=False, visible=False)
                    # Keep the serialized field at index 14 for the API and PNG Info.
                    with gr.Column(elem_id="aac_inputs", min_width=0):
                        gr.HTML(f'<div id="aac_fields" lang="{language()}"></div>', elem_id="aac_editor")
                        region_text = gr.Textbox(label=tr("人物別プロンプト", "Individual prompts"), lines=4,
                                                 placeholder=tr("A: <lora:名前:1>, red coat\nB: short blonde hair, blue jacket", "A: <lora:name:1>, red coat\nB: short blonde hair, blue jacket"),
                                                 info=tr("Aから順に1行ずつ。構図や画風は共通欄に入れます。", "One entry per line, starting with A. Put composition and style in the main prompt."),
                                                 elem_id="aac_region_text")
                    with gr.Column(elem_id="aac_layout", min_width=0):
                        place = gr.Checkbox(label=tr("位置を指定", "Set positions"), value=False, elem_id="aac_place")
                        coordinates = gr.Textbox(label=tr("配置（横・縦の中心座標）", "Center coordinates (x, y)"), lines=1,
                                                 placeholder='{"A":[2,2],"B":[4,2]}', elem_id="aac_coords")
                        gr.HTML('<div id="aac_board"></div>', elem_id="aac_board_box")
                    faces = gr.Checkbox(label=tr("顔位置に合わせて自動再生成", "Regenerate using face positions"), value=False, elem_id="aac_faces",
                                        info=tr("2〜4人の顔を区別できたとき、同じシードでもう一度生成します。", "Generate again with the same seed if two to four faces can be matched."))
                    with gr.Accordion(tr("詳細", "Advanced"), open=False, elem_id="aac_details"):
                        refine = gr.Checkbox(label=tr("生成途中で領域を補正", "Refine regions during sampling"), value=False, elem_id="aac_refine")
                        detail = gr.Checkbox(label=tr("ADetailerの顔補正に人物別設定を使う", "Use individual prompts in ADetailer"), value=True, elem_id="aac_ad",
                                             info=tr("検出した顔の位置に合わせ、共通プロンプトにその人物の指定を加えます。", "Add the matched person's prompt to the main prompt for each detected face."))
                        show = gr.Checkbox(label=tr("マスクを記録（赤 A・水色 B・黄 C・緑 D）", "Record mask (A red, B cyan, C yellow, D green)"), value=False)
                        timing = gr.Slider(1, 15, value=2, step=1, label=tr("推定ステップ", "Estimation step"), elem_id="aac_timing")
                        boundary = gr.Slider(0, 6, value=2, step=1, label=tr("境界の平滑化", "Edge smoothing"))
                        debug = gr.Checkbox(label=tr("デバッグ記録", "Save debug data"), value=False)
                        observe = gr.Checkbox(label=tr("観測のみ（人物別の指定を適用しない）", "Observe only (skip individual conditioning)"), value=False)
                        with gr.Row():
                            view = gr.Button(tr("直近のマスクを確認", "Show last mask"), size="sm")
                            reset = gr.Button(tr("詳細を初期値に戻す", "Reset advanced settings"), size="sm")
                        picture = gr.Image(label=tr("記録済みマスク", "Saved mask"), interactive=False, visible=False, height=220)
                        view.click(last_mask, None, picture)
                        options = [show, timing, boundary, debug, observe]
                        reset.click(lambda: (False, 2, 2, False, False, False, True), None, [*options, refine, detail])
                        reference_data = gr.Textbox(value="", elem_id="aac_reference_data", elem_classes=["aac-hidden"],
                                                    show_label=False, container=False)
        controls = [enabled, *pair, *options, mode, regions, region_text, faces, refine, detail, place, coordinates, reference_data]
        for control in controls:
            control.do_not_save_to_config = True
        self.infotext_fields = infotext.bind(controls[:20], warn)
        def restore_refs(params):
            if params.get("AutoCast SnapRef"):
                warn(tr("参照画像を選び直してください", "Reselect the reference images."))
                match = infotext.reference_settings(params)
                return gr.update(value="reselect:" + (match[0] if match else ""))
            values = params.get("_aac_values", {})
            marker = isinstance(values, dict) and values.get(18) and not values.get(14)
            return gr.update(value="reset:one" if marker else "reset")
        self.infotext_fields.append((reference_data, restore_refs))
        return controls

    def before_process_batch(self, p, enabled=False, *args, **kwargs):
        if not enabled:
            return
        def parse(original):
            cfg = prepare(p, args)
            if cfg is None:
                return original()
            original()
            cfg["parsed"] = p.prompts[0]
            def condition(setup):
                finalize(p, cfg)
                setup()
                if len(p.c.batch[0]) != 1 or len(p.c.batch[0][0].schedules) != 1:
                    raise ValueError(tr("条件が分割されました", "Multiple conditioning entries are not supported."))
                cfg["conditioning"] = p.c
                image = getattr(p, "firstpass_image", None)
                if image is not None and p.enable_hr:
                    from forge_autocast import hires
                    cfg["output"]["layout"] = hires.restore(image, hires.signature(cfg))
                    if cfg["detail"] and not cfg["options"][-1]:
                        from forge_autocast import detail
                        detail.enable(p, cfg, warn)
                    p._aac_hr = cfg["second_pass"]
                else:
                    p._aac = cfg
            once(p, "setup_conds", condition)
        once(p, "parse_extra_network_prompts", parse)

    def process_before_every_sampling(self, p, enabled=False, *args, **kwargs):
        if not enabled:
            return
        if p.is_hr_pass and hasattr(p, "_aac_hr"):
            def second(original, *pargs, **kw):
                cfg = p._aac_hr
                del p._aac_hr
                if p.hr_c is None or len(p.hr_c.batch[0]) != 1 or len(p.hr_c.batch[0][0].schedules) != 1:
                    raise ValueError(tr("Hires.fixの条件が分割されました", "Multiple Hires.fix conditioning entries are not supported."))
                cfg["conditioning"] = p.hr_c
                result = Session(p, cfg).sample(original, *pargs, **kw)
                h, w = cfg["output"]["layout"].shape[-2:]
                p.extra_generation_params["AutoCast Hires"] = f"{w}x{h}"
                return result
            once(p.sampler, "sample_img2img", second)
            return
        if not hasattr(p, "_aac"):
            return
        def apply(original, *pargs, **kw):
            cfg = p._aac
            del p._aac
            if cfg["detail"] and not cfg["options"][-1]:
                from forge_autocast import detail
                detail.enable(p, cfg, warn)
            if not p.enable_hr and not cfg["options"][-1]:
                from forge_autocast import hires
                p._aac_gallery = hires.signature(cfg), cfg.setdefault("output", {})
            if cfg.get("faces"):
                from forge_autocast.faces import automatic
                result = automatic(p, cfg, original, pargs, kw)
            else:
                result = Session(p, cfg).sample(original, *pargs, **kw)
            if "second_pass" in cfg:
                p._aac_hr = cfg["second_pass"]
            return result
        once(p.sampler, "sample", apply)

    def postprocess_image_after_composite(self, p, pp, *args, **kwargs):
        if hasattr(p, "_aac_gallery"):
            from forge_autocast import hires
            identity, output = p._aac_gallery
            del p._aac_gallery
            hires.remember(pp.image, identity, output.get("layout"))

    def postprocess_batch_list(self, p, pp, enabled=False, *args, **kwargs):
        if enabled and hasattr(p, "_aac_detail"):
            from forge_autocast import detail
            state = p._aac_detail
            del p._aac_detail
            detail.attach(p, state, warn)
