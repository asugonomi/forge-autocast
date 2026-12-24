"""Optional bridge to the independently installed SnapRef-Forge-Neo 0e0179f."""
import hashlib
from functools import lru_cache
from pathlib import Path


from .language import tr
from .references import gates, route


@lru_cache(maxsize=2)
def verify(path, size, mtime):
    # Only file identity is cached, never a loaded adapter or user input.
    expected = {"snapref_v3.safetensors": "bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655",
                "snapref_v3_fp8.safetensors": "453284ed07ca4ffc3e7f51ab1f141d8f08c8cd5e4341fdc74f65a292c209bec8"}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected[path.name]:
        raise ValueError(tr("公式SnapRef v3の重みを確認してください", "Check the official SnapRef v3 weight file."))


def installed():
    try:
        from snapref_forge import core, integration
    except ImportError as exc:
        raise ValueError(tr("公式SnapRef-Forge-Neo 0e0179f が必要です",
                            "Install SnapRef-Forge-Neo 0e0179f.")) from exc
    for module, expected in (
        (core, "8ff6bafa0eb047fba785a72547c93c4a66db8d8a5f56e022ba97cd4191932750"),
        (integration, "a63c6f4795ecf5c9b5fad41af0a8129550c16b15035d0e424674e285d99dcac0"),
    ):
        source = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(tr("未対応のSnapRefです。0e0179f を使用してください",
                                "Unsupported SnapRef. Use 0e0179f."))
    return core, integration


def attach(stack, owner, payload):
    from modules import shared
    from modules.prompt_parser import SdConditioning
    from backend import utils

    model = owner.p.sd_model
    objects = model.forge_objects
    original = objects.unet
    opts = original.model_options
    if "snapref_forge" in opts.get("transformer_options", {}) or shared.opts.anima_do_reference:
        raise ValueError(tr("公式SnapRefとAnimaの参照をオフにしてください", "Disable the SnapRef panel and Anima Reference."))
    if any(k.endswith(".self_attn.forward") for k in original.object_patches):
        raise ValueError(tr("参照と競合するモデル拡張をオフにしてください", "Disable conflicting model wrappers."))
    core, api = installed()
    precision, rows = payload
    filename = "snapref_v3" + ("_fp8" if precision == "fp8" else "") + ".safetensors"
    path = Path(core.__file__).resolve().parents[1] / "models" / filename
    if not path.is_file():
        raise ValueError(f"https://huggingface.co/0ppxnhximxr/snapref-v3 → SnapRef-Forge-Neo/models/{filename}")
    stat = path.stat()
    verify(path, stat.st_size, stat.st_mtime_ns)
    adapter = core.Adapter(path)
    modes = [r.mode for r in rows]
    for mode in dict.fromkeys(modes):
        adapter.check_mode(mode, filename)
    latents = [api.encode_image(r.image, objects.vae, .4) for r in rows]
    context = model.get_learned_conditioning(SdConditioning([""], is_negative_prompt=True))[0]
    indices = [r.index for r in rows]
    # A single unplaced subject owns the entire image. Use the official
    # attention directly (including its numerical and device fallbacks).
    whole = len(owner.config["paths"]) == 1 and not owner.config.get("points")

    class Local(api.Session):
        masks = None
        calls = 0
        captures = 0

        def capture(self, *args, **kwargs):
            self.captures += 1
            return super().capture(*args, **kwargs)

        def self_attention(self, attn, forward, index):
            native = super().self_attention(attn, forward, index)

            def apply(x, context=None, rope_emb=None, transformer_options=None):
                if self.kv is None or self.record is not None:
                    return native(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
                if self.rows != [owner.row] or owner.mask is None:
                    raise ValueError("AutoCast: SnapRef CFG or layout mismatch")
                if whole:
                    self.calls += 1
                    return native(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
                q, k, v = attn.compute_qkv(x, context, rope_emb=rope_emb)
                if self.masks is None:
                    self.masks = gates(owner.mask, indices, q.size(1))
                    if owner.debug:
                        print(f"[AutoCast] Q={tuple(q.shape)} KV={tuple(self.kv[index][0].shape)} "
                              f"sizes={self.sizes} dtype={q.dtype} device={q.device} row={owner.row}")
                out = route(q, k, v, self.kv[index], self.sizes, self.biases,
                            self.masks, owner.row, core._lse_attention)
                self.calls += 1
                return attn.output_dropout(attn.output_proj(out))
            return apply

    session = Local(adapter, latents, context, modes, [r.weight for r in rows])
    patched = session.patch(original)
    def release():
        session.clear()
        session.masks = None
        session.refs.clear()
        session.context = None
        session.adapter = None
        if objects.unet is patched:
            objects.unet = original
        # A resident patcher may outlive sampling. Remove only our own methods.
        for key, method in patched.object_patches.items():
            if original.object_patches.get(key) is method:
                continue
            if utils.get_attr(patched.model, key) is method and key in patched.object_patches_backup:
                utils.set_attr_raw(patched.model, key, patched.object_patches_backup[key])
        patched.object_patches = original.object_patches.copy()

    stack.callback(release)
    objects.unet = patched
    return session
