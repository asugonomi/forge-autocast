"""Transfer one job's first-pass layout to the token grid of Hires.fix."""
from .language import tr
from collections import OrderedDict
from hashlib import sha256
from threading import Lock

from PIL import Image
import torch
from torch.nn import functional as F

from . import catalog as db


# Keep only CPU layouts. A gallery may contain older selections with the
# same seed, so never reuse the last job or a seed alone.
_recent = OrderedDict()
_lock = Lock()


def signature(cfg):
    identity = ()
    if cfg.get("refs"):
        precision, rows = cfg["refs"]
        identity = (precision, tuple((r.index, r.mode, r.weight, r.image.size, sha256(r.image.tobytes()).digest())
                                     for r in rows))
    return (tuple(cfg["ids"]), tuple(cfg["pair"]), tuple(cfg["descriptions"] or ()), identity,
            tuple(sorted((key, tuple(value)) for key, value in cfg["points"].items())))


def image_key(image):
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return image.size, sha256(rgb.tobytes()).digest()


def remember(image, identity, layout):
    if not isinstance(image, Image.Image) or layout is None:
        return
    key = image_key(image)
    with _lock:
        _recent[key] = (identity, layout)
        _recent.move_to_end(key)
        while len(_recent) > 32:
            _recent.popitem(last=False)


def restore(image, identity):
    key = image_key(image)
    with _lock:
        result = _recent.get(key)
    if result is None:
        raise ValueError(tr("元の人物領域がありません。同じ起動中にAutoCastで生成した直近32枚から元画像を選んでください", "No matching layout. Select one of the last 32 original AutoCast images from this session."))
    if identity != result[0]:
        raise ValueError(tr("人物の指定が元画像と異なります。人物欄と位置を元の設定に戻してください", "Restore the original individual prompts and positions before upscaling."))
    return result[1]


def prepare(p, source, cleaned, paths, ids, warn):
    if getattr(p, "firstpass_image", None) is not None and not isinstance(p.firstpass_image, Image.Image):
        raise ValueError(tr("拡大元の画像を取得できません", "Could not read the source image."))
    if getattr(p, "hr_checkpoint_name", None) not in (None, "", "Use same checkpoint"):
        raise ValueError(tr("Hires.fixのモデルを「Use same checkpoint」にしてください", "Set the Hires.fix checkpoint to Use same checkpoint."))
    modules = getattr(p, "hr_additional_modules", None)
    # The API leaves this field at None when omitted. Forge expects an
    # iterable at the pass boundary. Keep the first pass modules for this job.
    if modules is None:
        p.hr_additional_modules = ["Use same choices"]
    elif "Use same choices" not in modules:
        raise ValueError(tr("Hires.fixの追加モジュールを「Use same choices」にしてください", "Set Hires.fix additional modules to Use same choices."))
    if not p.all_hr_prompts or len(p.all_hr_prompts) != 1:
        raise ValueError(tr("Hires.fixのプロンプトを1件だけ指定してください", "Provide a single Hires.fix prompt."))
    high = p.all_hr_prompts[0]
    if high == source:
        high = cleaned
    elif any(paths):
        high = db.strip_selected(high, paths, ids, warn)
    p.all_hr_prompts = [high]


def resize(layout, grid, crop=(0, 0)):
    """Use image coordinates, including the host's optional latent-space center crop."""
    if (layout.ndim != 3 or min(layout.shape) <= 0 or len(grid) != 2 or min(grid) <= 0
            or not torch.isfinite(layout).all() or min(crop) < 0):
        raise ValueError(tr("Hires.fixの元の人物領域を確認できません", "Invalid source layout for Hires.fix."))
    data = layout[None].float()
    if any(crop):
        # Two latent pixels per Anima image token. The host takes the extra
        # pixel off the far edge for an odd crop.
        axes = []
        for size, trim in zip(grid, crop):
            axes.append(((torch.arange(size, device=data.device)+.5)*2 + trim//2)
                        * (2/(size*2+trim)) - 1)
        y, x = torch.meshgrid(*axes, indexing="ij")
        mapped = F.grid_sample(data, torch.stack((x,y),-1)[None], padding_mode="border", align_corners=False)
    else:
        mapped = F.interpolate(data, size=grid, mode="bilinear", align_corners=False)
    weights = mapped[0].flatten(1).clamp(0, 1)
    weights /= weights.sum(0, keepdim=True).clamp_min(1.)
    if weights.sum(1).min() <= 0:
        raise ValueError(tr("Hires.fixの拡大後に人物領域が残っていません", "A region disappeared after Hires.fix."))
    return weights
