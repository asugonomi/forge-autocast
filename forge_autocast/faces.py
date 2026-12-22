"""Optional single retry with a mask inferred from the current draft only."""
from .language import tr
import hashlib
import os
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import torch

from .catalog import LOCAL

DETECTOR = "99coins_anime_girl_face_m_seg.pt"
DIGEST = "ccda3a4a959b87d44aedbb8e94449c2fcb96a1bca35d31d71712a0757380d31e"


def guided(old, faces, grid):
    n = len(old)
    if not 2 <= n <= 4 or len(faces) != n or old.shape[1] != grid[0] * grid[1]:
        raise ValueError(tr("顔と人物領域の数が一致しません", "The face and person counts differ."))
    centers = old.new_tensor(faces)
    if (centers.shape != (n, 4) or not torch.isfinite(centers).all()
            or centers.min() <= 0 or centers.max() > 1
            or torch.pdist(centers[:, :2]).min() < .035):
        raise ValueError(tr("顔位置を区別できません", "The face positions are indistinguishable."))
    y, x = torch.meshgrid(*[(torch.arange(sz, device=old.device)+.5)/sz for sz in grid], indexing="ij")
    fx, fy, w, h = centers.T[:, :, None]
    dx, dy = x.flatten() - fx, y.flatten() - fy
    face = torch.exp(-2*((dx/w)**2+(dy/h)**2))
    pref = ((face/face.sum(1, keepdim=True).clamp_min(1e-8)) @ old.T).cpu().tolist()
    # Use each face exactly once. Do not assume left-to-right prompt order.
    def total(order):
        return sum(pref[j][i] for i, j in enumerate(order))
    best, second = sorted(permutations(range(n)), key=total, reverse=True)[:2]
    if total(best) - total(second) < 1e-5:
        raise ValueError(tr("顔と人物の対応が曖昧です", "The faces could not be matched reliably."))
    # Extend support downward. A lower face takes precedence over the torso behind it.
    depth = dy.clamp(min=0.)
    dx = dx - (fx-.5)*.58*depth.clamp(max=.52)
    wide = (w*.4+.071).clamp(.084,.14)
    norm_x = dx/wide
    norm_y = dy.clamp(max=0)/(.08+h*.4) + torch.minimum(depth,h*.83)/(.085+h*.42) + .67*depth
    cost = norm_x.square()+norm_y.square()+4.6*depth
    score = -cost + 1.6*face
    fg = (1-(cost.amin(0)-3.3)/2.7).clamp(0,1)
    mask = (score[list(best)]*7).softmax(0)*fg
    if not torch.isfinite(mask).all() or mask.mean(1).min() < .018 or mask.sum(0).max() > 1.0001:
        raise ValueError(tr("顔から有効な領域を推定できません", "Could not estimate valid regions from faces."))
    return mask, dict(centers=centers[list(best)].tolist(), face_order=list(best), mass=mask.mean(1).tolist())


@contextmanager
def _offline():
    env = {"YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true"}
    prev = {k: os.environ.get(k) for k in env}
    threads = torch.get_num_threads()
    try:
        os.environ.update(env)
        yield
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        for k, val in prev.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


@lru_cache(maxsize=1)
def _detector(path, size, mtime):
    # Only accept the local checkpoint used for this experiment. Never fetch weights.
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(tr("検証済みの顔検出モデルと異なるファイルです", "The detector does not match the verified model file."))
    from ultralytics import YOLO
    return YOLO(str(path), task="segment")


def detect(image):
    from modules.paths_internal import models_path
    path = Path(models_path) / "adetailer" / "segm" / DETECTOR
    if not path.is_file():
        raise ValueError(tr(f"顔検出モデルが見つかりません（{DETECTOR}）", f"Face detector not found ({DETECTOR})"))
    st = path.stat()
    with _offline():
        net = _detector(path, st.st_size, st.st_mtime_ns)
        try:
            result = net.predict(image, device="cpu", imgsz=896, classes=[0], conf=.4, iou=.52,
                                 verbose=False, save=False, show=False)[0]
            boxes = result.boxes.xywhn.cpu().tolist()
            return [b for b in boxes if min(b[2:]) >= .04]
        finally:
            # Ultralytics retains its last inputs and results on the predictor.
            net.predictor = None


def draft_image(model, samples):
    from modules.processing import decode_latent_batch
    from PIL import Image
    tensor = decode_latent_batch(model, samples, target_device=torch.device("cpu"), check_for_nans=True)[0].float()
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 3 or tensor.shape[0] != 3 or not torch.isfinite(tensor).all():
        raise ValueError(tr("初回画像をRGBに変換できません", "Could not convert the initial image to RGB."))
    pixels = ((tensor+1)/2).clamp(0,1).mul(255).byte().permute(1,2,0)
    return Image.fromarray(pixels.numpy())


def _check_stop(state, p):
    if state.interrupted or state.skipped:
        p.do_not_save_samples = p.do_not_save_grid = True
        raise RuntimeError(tr("生成を中断しました。途中画像は保存していません", "Generation canceled. No intermediate image was saved."))


def _copy_streams(p):
    # Forge has already drawn the initial latent. Take the job's *next*
    # per-image RNG states, including any seed delta or variation handling.
    streams = getattr(getattr(p, "rng", None), "generators", None)
    if streams is None:
        return None
    return [g.clone_state() if isinstance(g, torch.Generator) else deepcopy(g) for g in streams]


@contextmanager
def _retry_streams(p, streams):
    # Forge's noise helper holds the ImageRNG object. Keep that object, and
    # put the first pass's advanced generators back even if sampling aborts.
    if streams is None:
        yield
        return
    rng = p.rng
    original = rng.generators
    try:
        rng.generators = streams
        yield
    finally:
        rng.generators = original


def automatic(p, cfg, original, args, kwargs):
    from modules import shared, sd_samplers
    from .engine import Session
    state = shared.state
    from .placement import item_ids
    props = item_ids(cfg.get("points", {}))
    people = [i for i in range(len(cfg["ids"])) if i not in props]
    target = len(people)
    if len(args) < 2 or args[0] is not p or not torch.is_tensor(args[1]):
        raise ValueError(tr("初期ノイズを取得できません", "Could not retrieve the initial noise."))
    retry_args = (p, args[1].clone(), *args[2:])
    streams = _copy_streams(p)
    first = Session(p, cfg)
    state.job_count += 1
    advanced = False
    old_text = state.textinfo
    try:
        state.textinfo = tr("AutoCast　初回生成", "AutoCast · First pass")
        draft = first.sample(original, *args, **kwargs)
        _check_stop(state, p)
        state.textinfo = tr("AutoCast　顔を検出中", "AutoCast · Detecting faces")
        try:
            image = draft_image(p.sd_model, draft)
            boxes = detect(image)
            if len(boxes) != target:
                raise ValueError(tr(f"顔の検出数 {len(boxes)} / 対象 {target}", f"Detected {len(boxes)} faces, expected {target}"))
            mask, details = guided(first.draft_mask[people], boxes, first.grid)
            if props:
                combined = first.draft_mask.clone().float()
                room = (1-combined[sorted(props)].sum(0)).clamp(0, 1)
                combined[people] = mask.float()*room
                mask = combined
                details["mass"] = mask.mean(1).tolist()
        except Exception as exc:
            _check_stop(state, p)
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            print(tr("[AutoCast] 顔位置による再生成を省略:", "[AutoCast] Skipping face-guided regeneration"), exc)
            p.extra_generation_params["AutoCast Faces"] = tr(f"初回を使用（{reason}）", f"Kept first pass ({reason})")
            return draft
        _check_stop(state, p)
        state.nextjob()
        advanced = True
        state.textinfo = tr("AutoCast　顔位置に合わせて再生成", "AutoCast · Regenerating from face positions")
        next_cfg = dict(cfg, correction=(mask, details, first.grid))
        sampler = p.sampler
        try:
            p.sampler = sd_samplers.create_sampler(p.sampler_name, p.sd_model)
            with _retry_streams(p, streams):
                result = Session(p, next_cfg).sample(p.sampler.sample, *retry_args, **kwargs)
        finally:
            p.sampler = sampler
        _check_stop(state, p)
        p.extra_generation_params["AutoCast Faces"] = tr(f"再生成（{target}人）", f"Regenerated ({target} people)")
        return result
    finally:
        if not advanced:
            state.job_count -= 1
        state.textinfo = old_text
