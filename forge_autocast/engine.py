"""One sampling call owns all hooks, including on cancellation."""
from .language import tr
import json
import threading
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
from PIL import Image

from .catalog import LOCAL
from . import regional, refinement, parts, placement
from .routing import adapters, block_sources, evidence, estimate, residual


def preview(mask, grid, filename):
    import colorsys
    colors = [(1., 0., 0.), (0., .7, 1.), (1., .85, 0.)]
    colors.extend(colorsys.hsv_to_rgb((.36+i*.618)%1, .9, 1.) for i in range(len(mask)-3))
    rgb = mask.T @ mask.new_tensor(colors[:len(mask)])
    data = (rgb.clamp(0, 1)*255).byte().cpu().numpy()
    return Image.fromarray(data.reshape(*grid, 3)).resize((grid[1]*5, grid[0]*5)).save(LOCAL/filename)


def identity_bias(masks, index, strength, sharpen=False):
    """Only positive strengths reinforce a person's own unique text keys."""
    own = masks[index]
    other = masks[1-index] if len(masks) == 2 else masks.sum(0) - own
    if len(masks) == 3 and sharpen:
        # Sharpen only the selected identities, leaving common tokens alone.
        boost = 1.15 if strength > 0 else 0.
        return min(1., abs(strength)) * (boost*own - 7*other)
    boost = .65 if strength > 0 else 0.
    return min(1., abs(strength)) * (boost*own - 4*other)


def split_signed(context, width):
    if context.shape[-1] != width + 1:
        raise ValueError(tr("符号付きテキスト条件の幅が一致しません", "Signed text conditioning has an unexpected width."))
    return context[..., :-1].contiguous(), context[..., -1:]


def signed_projection(value, signs):
    # The extra rows (cue and regional prompts) were encoded independently.
    n = signs.shape[0]
    # Longer regional rows can pad the shared K/V projection.
    if signs.size(-2) < value.size(-2):
        signs = torch.nn.functional.pad(signs, (0, 0, 0, value.size(-2) - signs.size(-2)), value=1)
    main = value[:n] * signs.to(value)
    return main if len(value) == n else torch.cat((main, value[n:]))


def _target_blocks(apply, blocks):
    # Native Tools installs its block wrappers *inside* DenoisePass.run.
    # Only target calls have a CFG layout. A reference must not initialize
    # a TeaCache entry or replay a block, even on the first denoise step.
    originals = [(block, block.forward) for block in blocks]

    def dispatch(plain, target, *args, **kwargs):
        forward = target if kwargs.get("transformer_options") else plain
        return forward(*args, **kwargs)

    def guarded(*args, **kwargs):
        with ExitStack() as scope:
            for block, plain in originals:
                if block.forward != plain:
                    forward = partial(dispatch, plain, block.forward)
                    scope.enter_context(patch.object(block, "forward", forward))
            return apply(*args, **kwargs)
    return guarded


class Session:
    def __init__(self, p, config):
        self.p = p
        self.snap = False
        self.config = config
        self.show, self.when, self.radius, self.debug, self.observe = config["options"]
        self.when, self.radius = int(self.when), int(self.radius)
        self.thread = threading.get_ident()
        self.maps, self.rows, self.visited = [], set(), set()
        self.grid = self.mask = self.positions = self.row = None
        self.calls = 0
        self.local = self.local_hits = None
        self.local_count = 0
        self.layers = {}
        self.biases = {}
        self.points = config.get("points", {}) if not config.get("hires") else {}
        self.guidance = {}
        self.single_grid = None
        self.initial = None
        self.checkpoints = (refinement.checkpoints(self.when, p.steps)
                            if config.get("refine") and not self.observe and config.get("correction") is None else set())
        self.spatial = bool(config.get("spatial"))
        if self.spatial:
            self.checkpoints = set()
        self.stacked = (bool(self.checkpoints) and 2 <= len(self.points) <= 4
                        and len(self.points) == len(config["paths"]) and not placement.item_ids(self.points)
                        and placement.stacked(self.points))
        if self.stacked:
            # One high-confidence alignment before clothing details settle.
            self.checkpoints = {max(self.when+1, round(p.steps*.24))}
        self.collected = None
        self.cues, self.cue_weights = None, None
        self.cue_maps = []
        self.info = dict(positions=config["hits"], steps=[], blocks=[], observe=self.observe)

    def block(self, module, args, kwargs):
        if threading.get_ident() != self.thread:
            return
        opt = kwargs["transformer_options"]
        # SnapRef records references by calling the blocks without a CFG batch.
        # No regional text, target grid, signs or LoRA may enter this stream.
        self.recording = self.snap and not opt
        if self.recording:
            self.row = None
            return
        rows = opt["cond_indices"]
        self.rows.add(tuple(opt["cond_or_uncond"]))
        self.row = None
        if not rows:
            return
        x = args[0]
        if x.ndim != 5 or x.size(1) != 1 or len(rows) != 1:
            raise ValueError(tr("静止画1枚・正条件1行のみ対応しています", "Use a single still image and one positive conditioning row."))
        grid = tuple(x.shape[2:4])
        if self.grid is not None and grid != self.grid:
            raise ValueError(tr("処理中に画像格子が変化しました", "The image grid changed during sampling."))
        self.grid = grid
        self.row = rows[0]
        self.step = self.p.sampler.model_wrap_cfg.step
        if self.positions is None:
            expected = self.config["conditioning"].batch[0][0].schedules[0].cond
            actual = args[2][self.row]
            if getattr(self, "signs", None) is not None:
                expected, signs = split_signed(expected, actual.shape[-1])
                if not torch.equal(self.signs[self.row], signs.to(actual)):
                    raise ValueError(tr("正条件の符号が変更されました", "Positive conditioning signs changed."))
            if not torch.equal(actual, expected.to(actual)):
                raise ValueError(tr("正条件が生成直前に変化しました。プロンプトや条件を変更する拡張を確認してください", "Positive conditioning changed before sampling. Check other prompt and conditioning extensions."))
            self.info["conditioning_verified"] = True
            self.positions = [torch.tensor(hit, device=x.device) for hit in self.config["hits"]]
            self.info.update(grid=grid, device=str(x.device), dtype=str(x.dtype))
            if self.spatial and not self.config.get("hires"):
                self.info["routing"] = "spatial"
                mask = placement.fallback(grid, len(self.config["paths"]), self.points, x.device)
                if self.config.get("correction") is not None:
                    mask, _, previous_grid = self.config["correction"]
                    if grid != previous_grid:
                        raise ValueError(tr("再生成前後の画像サイズが一致しません", "The image size changed between passes."))
                elif self.config.get("faces"):
                    self.draft_mask = mask.detach()
                self.mask = mask.to(x)
                if self.show or self.debug:
                    LOCAL.mkdir(exist_ok=True)
                    preview(mask, grid, "mask.png")
            elif (self.local is not None and len(self.points) >= 2
                    and len(self.points) == len(self.config["paths"])
                    and not any(self.config["paths"]) and not placement.item_ids(self.points)):
                self.initial = placement.initial(grid, self.points, x.device).to(x)
                self.info["early_tags"] = True
            if self.config.get("hires"):
                from .hires import resize
                layout = self.config["output"]["layout"]
                mask = resize(layout, grid, (self.p.truncate_y, self.p.truncate_x))
                self.info.update(source_grid=tuple(layout.shape[-2:]), mass=mask.mean(1).tolist())
                self.mask = mask.to(x)
                if self.show or self.debug:
                    LOCAL.mkdir(exist_ok=True)
                    preview(mask, grid, "mask.png")
        if self.collected is not None and self.step > self.collected:
            if self.stacked:
                mask, info = placement.follow(torch.stack(self.cue_maps), self.mask, grid, self.points)
                self.cue_maps.clear()
            elif self.points:
                try:
                    update, _, _ = placement.layout(self.maps, grid, self.radius, self.points)
                    mask, info = refinement.continuous(self.mask, update)
                except ValueError as exc:
                    mask, info = self.mask, dict(applied=False, reason=str(exc))
            else:
                mask, info = refinement.refine(self.mask, self.maps, grid, self.radius, None in self.config["paths"])
            if self.cue_maps:
                signals = torch.stack(self.cue_maps)
                self.cue_maps.clear()
                identities = torch.stack([a for a, _ in self.maps]).mean(0)
                mask, active, anatomy = parts.fit(signals, mask, identities, grid)
                info["parts"] = anatomy
                info["applied"] |= anatomy["applied"]
                if self.debug:
                    preview(active, grid, "parts.png")
            self.maps.clear()
            self.info.setdefault("updates", []).append(dict(info, step=self.step))
            self.collected = None
            if info["applied"]:
                self.mask = mask.to(x)
                self.biases.clear()
                if self.config.get("faces"):
                    self.draft_mask = mask.detach()
                if self.show or self.debug:
                    preview(mask, grid, "mask.png")
        if self.mask is None and self.step >= self.when:
            if self.points:
                mask, qk, stats = placement.layout(self.maps, grid, self.radius, self.points)
                self.biases.clear()
                self.guidance.clear()
                self.initial = None
            else:
                mask, qk, stats = estimate(self.maps, grid, self.radius, None in self.config["paths"])
            if self.config.get("correction") is not None:
                mask, details, previous_grid = self.config["correction"]
                if grid != previous_grid:
                    raise ValueError(tr("再生成前後の画像サイズが一致しません", "The image size changed between passes."))
                stats = dict(details, face_pass=2)
            elif self.config.get("faces"):
                self.draft_mask = mask.detach()
                stats.update(face_pass=1)
            self.info.update(stats)
            self.mask = mask.to(x)
            self.maps.clear()
            if self.show or self.debug:
                LOCAL.mkdir(exist_ok=True)
                preview(mask, grid, "mask.png")
                if self.checkpoints and self.debug:
                    preview(mask, grid, "initial.png")
                preview((qk+0.4)/1.4, grid, "response.png")

    def cross(self, index, module, args, kwargs):
        if threading.get_ident() != self.thread or self.row is None:
            return
        active = self.mask if self.mask is not None else self.initial
        use_regions = self.local is not None and active is not None
        guide = bool(self.points and self.mask is None and not self.observe)
        if self.mask is not None:
            if self.observe or (not use_regions and (
                    not any(self.config["pair"][1::3]) or not 3 <= self.sources[index] <= 24)):
                return
        elif not guide and (index not in self.probes
              or self.step < self.when-3 or (self.step,index) in self.visited):
            return
        opts = dict(kwargs["transformer_options"])
        prior = opts.get("optimized_attention_override")
        if use_regions:
            if prior:
                raise ValueError(tr("人物別プロンプトと別のAttention変更処理が競合しています", "Another attention modification conflicts with individual prompts."))
            context = args[1]
            if self.local.device != context.device:
                self.local_hits = [ids.to(context.device) for ids in self.local_hits]
            self.local = self.local.to(context)
            shared_length = context.size(-2)
            lengths = self.config.get("region_lengths")
            width = max(shared_length, self.local.size(-2))
            sample_cues = (self.cues is not None and self.step in self.checkpoints
                           and index in self.probes and (self.step, index) not in self.visited)
            if sample_cues:
                self.cues = self.cues.to(context)
                self.cue_weights = self.cue_weights.to(context)
                width = max(width, self.cues.size(-2))
            rows = [regional.pad_tokens(context, width)]
            if sample_cues:
                rows.append(regional.pad_tokens(self.cues, width))
            rows.append(regional.pad_tokens(self.local, width))
            args = (args[0], torch.cat(rows), *args[2:])
        def inspect(fn, q, k, v, *rest, **kw):
            if q.ndim != 4 or q.size(2) != self.grid[0]*self.grid[1]:
                raise ValueError(tr("Cross Attention 画像格子が一致しません", "Cross-attention image grid mismatch."))
            if not self.spatial and k.size(2) <= max(map(max, self.config["hits"])):
                raise ValueError(tr("T5トークンが切り詰められています", "T5 tokens were truncated."))
            if use_regions and sample_cues:
                n = q.size(0)
                self.cue_maps.append(parts.maps(q[self.row], k[n, :, :self.cues.size(-2)], self.cue_weights))
                k, v = (torch.cat((z[:n], z[n+1:])) for z in (k, v))
            if (self.mask is not None and self.checkpoints and self.step in self.checkpoints
                    and index in self.probes and (self.step, index) not in self.visited):
                if not self.stacked:
                    self.maps.append(evidence(q[self.row], k[self.row], args[0][self.row], self.positions))
                self.collected = self.step
                self.visited.add((self.step, index))
            if (self.mask is None and index in self.probes and self.step >= self.when-3
                    and (self.step, index) not in self.visited):
                self.maps.append(evidence(q[self.row], k[self.row], args[0][self.row], self.positions))
                self.visited.add((self.step, index))
                if self.step not in self.info["steps"]:
                    self.info["steps"].append(self.step)
                if index not in self.info["blocks"]:
                    self.info["blocks"].append(index)
            if use_regions:
                if kw.get("mask") is not None:
                    raise ValueError(tr("別のAttentionマスクとの併用には未対応です", "Disable other attention masks when using AutoCast."))
                self.local_count += 1
                return regional.attend(fn, q, k, v, rest, kw, self.row, active.to(q), shared_length, lengths)
            if self.mask is None:
                if guide:
                    if prior or kw.get("mask") is not None:
                        raise ValueError(tr("位置指定と別のAttention変更処理が競合しています", "Another attention modification conflicts with placement."))
                    key = (q.size(0), self.row, k.size(2), q.dtype)
                    if key not in self.biases:
                        if not self.guidance:
                            self.guidance = placement.steer(self.points, self.grid, q.device)
                        bias = q.new_zeros((q.size(0), 1, q.size(2), k.size(2)))
                        for i, field in self.guidance.items():
                            bias[self.row, 0, :, self.positions[i]] = field[:, None].to(q)
                        self.biases[key] = bias
                    kw["mask"] = self.biases[key]
            else:
                key = (q.size(0), self.row, k.size(2), q.dtype)
                if key not in self.biases:
                    bias = q.new_zeros((q.size(0), 1, q.size(2), k.size(2)))
                    for i, pos in enumerate(self.positions):
                        strength = self.config["pair"][1+3*i]
                        offset = identity_bias(self.mask, i, strength, self.info.get("exclusive", False))
                        bias[self.row, 0, :, pos] = offset[:, None].to(q)
                    self.biases[key] = bias
                if kw.get("mask") is not None:
                    raise ValueError(tr("別のAttentionマスクとの併用には未対応です", "Disable other attention masks when using AutoCast."))
                kw["mask"] = self.biases[key]
            if prior:
                return prior(fn, q, k, v, *rest, **kw)
            return fn(q, k, v, *rest, **kw)
        opts["optimized_attention_override"] = inspect
        return args, dict(kwargs, transformer_options=opts)

    def apply(self, module, args, output):
        if threading.get_ident() != self.thread or self.row is None or self.mask is None:
            return
        if self.layers[module][0][-1]:
            if self.local is not None:
                regional.project_local(args[0], output, self.layers[module], self.local_hits)
            if self.spatial:
                # Never apply the adapter to shared K/V without a distinct word.
                return output
            length = args[0].numel() // (args[0].size(0)*args[0].size(-1))
            self.info.setdefault("text_shape", tuple(args[0].shape))
            if length <= max(map(max, self.config["hits"])):
                raise ValueError(tr(f"T5列とK/V長が不一致 {tuple(args[0].shape)}", f"T5 and key/value lengths differ {tuple(args[0].shape)}"))
        self.calls += 1
        return residual(args[0], output, self.layers[module], self.row, self.mask, self.positions)

    def shift_single(self, module, args, output):
        if (threading.get_ident() != self.thread or self.row is None
                or self.step >= round(self.p.steps * .43)):
            return
        x, time = args[:2]
        if self.single_grid is None:
            self.single_grid = placement.single_field(self.points["A"], x.shape[-2:], x.device)
            self.info["single"] = True
        result = output.clone()
        sigma = time[self.row] / self.time_scale
        result[self.row] = placement.guide_single(x[self.row], output[self.row], sigma,
                                                self.single_grid, 2.6/max(1., self.p.cfg_scale))
        return result

    def native_signs(self, stack, model):
        # Anima Native Tools appends one sign per token. Its V hook assumes
        # that the projected batch has no extra regional conditioning rows.
        options = getattr(self.p.sd_model.forge_objects.unet, "model_options", {})
        native = options.get("model_function_wrapper")
        owner = getattr(getattr(native, "func", None), "__self__", None)
        known = type(owner).__name__ == "DenoisePass" and getattr(owner, "blocks", None) is model.blocks
        snap = getattr(self, "snap", False)
        if snap and native and (not known or native.args not in ((), (None,))):
            raise ValueError(tr("SnapRefと併用できないモデル拡張をオフにしてください",
                                "Disable the incompatible model wrapper when using SnapRef."))
        if not known:
            return
        self.recording = False
        width = model.blocks[0].cross_attn.context_dim
        self.signs = None

        def run(apply, params):
            if snap and (owner.cached or owner.replay):
                apply = _target_blocks(apply, model.blocks)
            c = params["c"]
            context = c["c_crossattn"]
            if context.shape[-1] == width:
                return native(apply, params)
            plain, self.signs = split_signed(context, width)
            try:
                return native(apply, dict(params, c=dict(c, c_crossattn=plain)))
            finally:
                self.signs = None

        def sign(module, args, value):
            if self.signs is not None and not self.recording and threading.get_ident() == self.thread:
                return signed_projection(value, self.signs)

        for block in model.blocks:
            stack.callback(block.cross_attn.v_proj.register_forward_hook(sign).remove)
        stack.callback(options.__setitem__, "model_function_wrapper", native)
        options["model_function_wrapper"] = run

    def sample(self, original, *args, **kwargs):
        from modules import shared
        p = self.p
        prompts, conditioning = (p.hr_prompts, p.hr_c) if self.config.get("hires") else (p.prompts, p.c)
        if prompts != [self.config["prompt"]] or conditioning is not self.config["conditioning"]:
            raise ValueError(tr("AutoCast 条件作成後にプロンプトまたは条件が変更されました", "The prompt or conditioning changed after AutoCast prepared it."))
        model = p.sd_model.forge_objects.unet.model.diffusion_model
        if model is not self.config["model"]:
            raise ValueError(tr("AutoCast モデルが変更されました", "The model changed during AutoCast processing."))
        with ExitStack() as stack:
            try:
                if not self.observe:
                    if self.config.get("regions"):
                        if (self.checkpoints and 2 <= len(self.config["paths"]) <= 4
                                and not placement.item_ids(self.points)):
                            self.cues, self.cue_weights = parts.encode(p.sd_model)
                        self.local = regional.encode(p.sd_model, self.config)
                        if self.spatial:
                            tokens = torch.arange(self.local.size(2), device=self.local.device)
                            self.local_hits = [tokens] * len(self.local)
                        else:
                            self.local_hits = [torch.tensor(x, device=self.local.device) for x in self.config["local_hits"]]
                        self.info.update(regions=self.config["regions"], local_hits=self.config["local_hits"])
                    if any(self.config["paths"]):
                        self.layers, self.info["layers"] = adapters(model, self.config["paths"], self.config["pair"][1::3])
                    else:
                        self.info["layers"] = []
                stack.callback(model.blocks[0].register_forward_pre_hook(self.block, with_kwargs=True).remove)
                self.sources = block_sources(len(model.blocks))
                self.probes = {self.sources.index(i) for i in (5, 8, 11, 14, 17, 20, 23, 26)}
                self.info["model_blocks"] = len(self.sources)
                for i, depth in enumerate(self.sources):
                    if self.local is None and not 3 <= depth <= 26:
                        continue
                    stack.callback(model.blocks[i].cross_attn.register_forward_pre_hook(
                        partial(self.cross, i), with_kwargs=True).remove)
                for layer in self.layers:
                    stack.callback(layer.register_forward_hook(self.apply).remove)
                if (self.points and not self.observe and len(self.config["paths"]) == 1
                        and self.points["A"][:2] != [3,3]):
                    predictor = p.sd_model.forge_objects.unet.model.predictor
                    if getattr(predictor, "prediction_type", None) == "const":
                        self.time_scale = getattr(predictor, "multiplier", 1.)
                        stack.callback(model.register_forward_hook(self.shift_single).remove)
                reference = None
                if self.config.get("refs"):
                    from .snap_bridge import attach
                    reference = attach(stack, self, self.config["refs"])
                options = getattr(p.sd_model.forge_objects.unet, "model_options", {})
                self.snap = "snapref_forge" in options.get("transformer_options", {})
                if self.snap and not reference:
                    from .snap_bridge import installed
                    installed()
                self.native_signs(stack, model)
                result = original(*args, **kwargs)
                if shared.state.interrupted or shared.state.skipped:
                    p.do_not_save_samples = p.do_not_save_grid = True
                    raise RuntimeError(tr("生成を中断しました。途中画像は保存していません", "Generation canceled. No intermediate image was saved."))
                if reference:
                    if not reference.calls or not torch.isfinite(result).all():
                        raise ValueError("AutoCast: missing or non-finite reference output")
                    print(f"[AutoCast] SnapRef captures={reference.captures} routed={reference.calls}")
                if self.mask is None or (not self.observe and any(self.config["paths"]) and not self.calls):
                    raise ValueError(tr("AutoCast の処理に到達しませんでした。高速化・条件変更機能を確認してください", "AutoCast did not run. Check acceleration and conditioning extensions."))
                if self.local is not None and not self.local_count:
                    raise ValueError(tr("人物別の条件が適用されませんでした", "Individual conditioning was not applied."))
                if "output" in self.config:
                    self.config["output"]["layout"] = self.mask.detach().to(device="cpu", dtype=torch.float32).reshape(-1, *self.grid)
                return result
            finally:
                self.info.update(rows=sorted(self.rows), calls=self.calls)
                self.info.update(local_count=self.local_count)
                self.local = self.local_hits = None
                self.cues = self.cue_weights = None
                self.cue_maps.clear()
                self.biases.clear()
                self.guidance.clear()
                self.initial = None
                self.layers.clear()
                self.maps.clear()
                self.positions = self.mask = self.single_grid = None
                if self.debug:
                    LOCAL.mkdir(exist_ok=True)
                    filename = "hr.json" if self.config.get("hires") else "last.json"
                    (LOCAL/filename).write_text(json.dumps(self.info, indent=2), encoding="utf8")
                    print("[AutoCast]", self.info)
