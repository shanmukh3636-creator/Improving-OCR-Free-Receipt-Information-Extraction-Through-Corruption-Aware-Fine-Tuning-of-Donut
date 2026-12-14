import io, random
import numpy as np
import cv2
from PIL import Image

BOX = (960, 1280)   # (width, height) = model input size

# (low, high) ranges per level
LEVELS = {
    "blur":       {"mild": (3, 5),       "severe": (7, 11)},        # Gaussian kernel size (odd)
    "noise":      {"mild": (0.04, 0.08), "severe": (0.12, 0.20)},   # noise std as a fraction of 255
    "brightness": {"mild": (0.10, 0.20), "severe": (0.30, 0.40)},   # contrast/brightness shift
    "jpeg":       {"mild": (40, 60),     "severe": (10, 25)},       # JPEG quality
    "rotation":   {"mild": (2, 5),       "severe": (7, 10)},        # degrees
}
TYPES = list(LEVELS)


def to_model_res(img):
    """Shrink (never enlarge) to fit the model input box. Used by BOTH experiments."""
    img = img.convert("RGB").copy()
    img.thumbnail(BOX, Image.LANCZOS)
    return img


def _blur(img, v, rng):
    k = int(round(v))
    k += (k % 2 == 0)                                   # kernel must be odd
    return Image.fromarray(cv2.GaussianBlur(np.asarray(img), (k, k), 0))


def _noise(img, v, rng):
    a = np.asarray(img).astype(np.float32)
    g = np.random.default_rng(rng.randint(0, 2**31 - 1))
    return Image.fromarray(np.clip(a + g.normal(0, v * 255, a.shape), 0, 255).astype(np.uint8))


def _brightness(img, v, rng):
    alpha = 1 + rng.choice([-1, 1]) * v                 # contrast factor
    beta = rng.choice([-1, 1]) * v * 255 * 0.5          # brightness offset
    a = np.asarray(img).astype(np.float32)
    return Image.fromarray(np.clip(alpha * a + beta, 0, 255).astype(np.uint8))


def _jpeg(img, v, rng):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(v))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _rotation(img, v, rng):
    angle = rng.choice([-1, 1]) * v
    return img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))


FUNCS = {"blur": _blur, "noise": _noise, "brightness": _brightness, "jpeg": _jpeg, "rotation": _rotation}


def corrupt_once(img, kind, level, rng):
    """level: 'mild', 'severe' or 'any' (full range, used for training)."""
    if level == "any":
        lo, hi = LEVELS[kind]["mild"][0], LEVELS[kind]["severe"][1]
    else:
        lo, hi = LEVELS[kind][level]
    v = rng.randint(int(lo), int(hi)) if kind == "blur" else rng.uniform(lo, hi)
    return FUNCS[kind](img, v, rng)


class CorruptionAugment:
    """Experiment B: with prob p_clean keep the image clean, else apply 1-2 random corruptions."""
    def __init__(self, p_clean=0.5, rng=random):
        self.p_clean, self.rng = p_clean, rng

    def __call__(self, img):
        img = to_model_res(img)
        if self.rng.random() < self.p_clean:
            return img
        for kind in self.rng.sample(TYPES, self.rng.choice([1, 2])):
            img = corrupt_once(img, kind, "any", self.rng)
        return img
