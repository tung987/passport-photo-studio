"""
processor.py — AI image processing pipeline (multi-engine)

Engines:  birefnet | carvekit | rembg  (set BG_ENGINE in config.py)
Face:     MediaPipe solutions API → OpenCV Haar Cascade fallback
"""

import asyncio
import io
import logging
from functools import partial

import cv2
import numpy as np
from PIL import Image

from config import (
    BG_ENGINE,
    BIREFNET_MODEL,
    CARVEKIT_OBJECT_TYPE,
    CARVEKIT_SEG_NET,
    FACE_HEIGHT_RATIO,
    FOREGROUND_REFINEMENT,
    FOREGROUND_REFINEMENT_RADIUS,
    HEAD_PAD_BOTTOM,
    HEAD_PAD_TOP,
    PASSPORT_FORMATS,
    REMBG_MODEL,
)

logger = logging.getLogger("passport-studio.processor")


# ── Foreground blur-fusion refinement ─────────────────────────────────────────

def _fb_blur_fusion(img_np: np.ndarray, alpha: np.ndarray, r: int = 90) -> np.ndarray:
    """Fast Foreground Colour Estimation (Marco Forte / PhotoRoom technique)."""
    k = 2 * r + 1
    eps = 1e-7
    a3 = alpha[:, :, np.newaxis]
    F_blur  = cv2.blur(img_np, (k, k))
    a_blur  = cv2.blur(alpha,  (k, k))[:, :, np.newaxis]
    B_est   = np.clip(cv2.blur(img_np * (1 - a3), (k, k)) / (1 - a_blur + eps), 0, 1)
    F_est   = np.clip((F_blur - (1 - a_blur) * B_est) / (a_blur + eps), 0, 1)
    refined = a3 * img_np + (1 - a3) * F_est
    return np.clip(refined, 0, 1)


def apply_foreground_refinement(rgba: Image.Image, radius: int = 90) -> Image.Image:
    arr   = np.array(rgba).astype(np.float32) / 255.0
    rgb   = arr[:, :, :3]
    alpha = arr[:, :, 3]
    ref   = _fb_blur_fusion(rgb, alpha, r=radius)
    out   = np.concatenate(
        [(ref * 255).astype(np.uint8),
         (alpha * 255).astype(np.uint8)[:, :, np.newaxis]],
        axis=2,
    )
    return Image.fromarray(out, "RGBA")


# ── Image helpers ─────────────────────────────────────────────────────────────

def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _decode_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    try:
        import PIL.ImageOps
        img = PIL.ImageOps.exif_transpose(img)
    except Exception:
        pass
    return img.convert("RGB") if img.mode not in ("RGB", "RGBA") else img


def _apply_background(rgba: Image.Image, bg_color: str) -> Image.Image:
    rgb = _hex_to_rgb(bg_color)
    bg  = Image.new("RGBA", rgba.size, (*rgb, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    return bg.convert("RGB")


def _smart_crop(img: Image.Image, face: dict | None, fmt: dict) -> Image.Image:
    iw, ih = img.size
    ratio  = fmt["w"] / fmt["h"]
    if face:
        n  = face["bbox_norm"]
        fx, fy = n["x"] * iw, n["y"] * ih
        fw, fh = n["w"] * iw, n["h"] * ih
        head_top    = fy - fh * HEAD_PAD_TOP
        head_bottom = fy + fh * (1 + HEAD_PAD_BOTTOM)
        head_h      = head_bottom - head_top
        crop_h = head_h / FACE_HEIGHT_RATIO
        crop_w = crop_h * ratio
        crop_y = head_top - crop_h * 0.12
        crop_x = (fx + fw / 2) - crop_w / 2
        crop_x = max(0.0, min(crop_x, iw - crop_w))
        crop_y = max(0.0, min(crop_y, ih - crop_h))
        if crop_w <= iw and crop_h <= ih:
            return img.crop((int(crop_x), int(crop_y),
                             int(crop_x + crop_w), int(crop_y + crop_h)))
    return _centred_crop(img, ratio)


def _centred_crop(img: Image.Image, ratio: float) -> Image.Image:
    iw, ih = img.size
    if iw / ih > ratio:
        cw, ch = ih * ratio, ih
    else:
        cw, ch = iw, iw / ratio
    cx, cy = (iw - cw) / 2, (ih - ch) / 2
    return img.crop((int(cx), int(cy), int(cx + cw), int(cy + ch)))


def _mm_to_px(w: float, h: float, dpi: int) -> tuple[int, int]:
    return round(w / 25.4 * dpi), round(h / 25.4 * dpi)


def _encode(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    if fmt == "png":
        img.save(buf, "PNG", optimize=True)
    else:
        img.convert("RGB").save(buf, "JPEG", quality=95, subsampling=0)
    return buf.getvalue()


# ── Processor ─────────────────────────────────────────────────────────────────

class PassportProcessor:

    def __init__(self):
        self.ready             = False
        self._engine           = BG_ENGINE
        self._birefnet_model   = None
        self._birefnet_transform = None
        self._birefnet_device  = "cpu"
        self._rembg_session    = None
        self._carvekit_iface   = None
        self._face_detector    = None
        self._use_legacy_mp    = False   # True = mediapipe solutions; False = OpenCV cascade

    # ── Startup ───────────────────────────────────────────────────────────────

    async def initialize(self):
        await asyncio.get_event_loop().run_in_executor(None, self._load_models)
        self.ready = True
        logger.info(f"PassportProcessor ready  engine={self._engine}")

    def _load_models(self):
        logger.info(f"Loading BG engine: {self._engine}")
        if self._engine == "birefnet":
            self._load_birefnet()
        elif self._engine == "carvekit":
            self._load_carvekit()
        else:
            self._load_rembg()

        self._load_face_detector()

    # ── Engine loaders ────────────────────────────────────────────────────────

    def _load_birefnet(self):
        try:
            import torch
            from torchvision import transforms
            from transformers import AutoModelForImageSegmentation
            logger.info(f"Loading BiRefNet: {BIREFNET_MODEL} (~200 MB first run)...")
            model  = AutoModelForImageSegmentation.from_pretrained(
                BIREFNET_MODEL, trust_remote_code=True)
            device = "cuda" if _cuda_available() else "cpu"
            self._birefnet_model  = model.to(device).eval()
            self._birefnet_device = device
            self._birefnet_transform = transforms.Compose([
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            logger.info(f"BiRefNet ready on {device} ✓")
        except ImportError as exc:
            logger.error(f"BiRefNet import error: {exc}")
            logger.warning("Falling back to rembg.")
            self._engine = "rembg"
            self._load_rembg()

    def _load_carvekit(self):
        try:
            from carvekit.api.high import HiInterface
            logger.info(f"Loading Carvekit ({CARVEKIT_SEG_NET} + FBA, object={CARVEKIT_OBJECT_TYPE})...")
            self._carvekit_iface = HiInterface(
                object_type=CARVEKIT_OBJECT_TYPE,
                batch_size_seg=1, batch_size_matting=1,
                device="cuda" if _cuda_available() else "cpu",
                seg_mask_size=640 if CARVEKIT_SEG_NET == "tracer_b7" else 320,
                matting_mask_size=2048,
                trimap_prob_threshold=231, trimap_dilation=30, trimap_erosion_iters=5,
                fp16=False,
            )
            logger.info("Carvekit ready ✓")
        except ImportError as exc:
            logger.error(f"Carvekit import error: {exc}")
            logger.warning("Falling back to rembg.")
            self._engine = "rembg"
            self._load_rembg()

    def _load_rembg(self):
        from rembg import new_session
        logger.info(f"Loading rembg model: {REMBG_MODEL}...")
        self._rembg_session = new_session(REMBG_MODEL)
        logger.info("rembg ready ✓")

    def _load_face_detector(self):
        """Try MediaPipe solutions API first; fall back to OpenCV Haar Cascade."""
        try:
            from mediapipe.python.solutions import face_detection as mp_face
            self._face_detector = mp_face.FaceDetection(
                model_selection=1, min_detection_confidence=0.4)
            self._use_legacy_mp = True
            logger.info("MediaPipe face detection ready ✓")
        except Exception as exc:
            logger.warning(f"MediaPipe unavailable ({exc}) — using OpenCV Haar Cascade.")
            self._face_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self._use_legacy_mp = False
            logger.info("OpenCV Haar Cascade ready ✓")

    # ── Public async API ──────────────────────────────────────────────────────

    async def process(self, image_bytes, format_key, bg_color, dpi, output_type):
        fn = partial(self._process_sync, image_bytes=image_bytes,
                     format_key=format_key, bg_color=bg_color,
                     dpi=dpi, output_type=output_type)
        return await asyncio.get_event_loop().run_in_executor(None, fn)

    async def remove_bg_only(self, image_bytes, bg_color):
        return await asyncio.get_event_loop().run_in_executor(
            None, partial(self._remove_bg_sync, image_bytes=image_bytes, bg_color=bg_color))

    async def detect_face_only(self, image_bytes):
        return await asyncio.get_event_loop().run_in_executor(
            None, partial(self._detect_face_info, image_bytes=image_bytes))

    # ── Sync pipeline ─────────────────────────────────────────────────────────

    def _process_sync(self, image_bytes, format_key, bg_color, dpi, output_type):
        if format_key not in PASSPORT_FORMATS:
            raise ValueError(f"Unknown format '{format_key}'")
        fmt = PASSPORT_FORMATS[format_key]

        pil = _decode_image(image_bytes)
        logger.info(f"Image: {pil.size[0]}×{pil.size[1]}px")

        logger.info(f"[{self._engine}] Removing background...")
        rgba = self._remove_background(pil)

        if FOREGROUND_REFINEMENT:
            logger.info("Foreground refinement...")
            rgba = apply_foreground_refinement(rgba, FOREGROUND_REFINEMENT_RADIUS)

        logger.info("Detecting face...")
        face = self._detect_face(pil)

        flat    = _apply_background(rgba, bg_color)
        cropped = _smart_crop(flat, face, fmt)
        tw, th  = _mm_to_px(fmt["w"], fmt["h"], dpi)
        logger.info(f"Resize → {tw}×{th}px @ {dpi} DPI")
        final = cropped.resize((tw, th), Image.LANCZOS)

        return _encode(final, output_type), {
            "format": format_key, "country": fmt["country"],
            "width_mm": fmt["w"], "height_mm": fmt["h"],
            "width_px": tw, "height_px": th,
            "dpi": dpi, "bg_color": bg_color,
            "face_detected": face is not None,
            "face_confidence": face.get("confidence") if face else None,
        }

    def _remove_bg_sync(self, image_bytes, bg_color):
        pil  = _decode_image(image_bytes)
        rgba = self._remove_background(pil)
        if FOREGROUND_REFINEMENT:
            rgba = apply_foreground_refinement(rgba, FOREGROUND_REFINEMENT_RADIUS)
        if bg_color.lower() == "transparent":
            buf = io.BytesIO(); rgba.save(buf, "PNG"); return buf.getvalue()
        buf = io.BytesIO()
        _apply_background(rgba, bg_color).save(buf, "PNG")
        return buf.getvalue()

    def _detect_face_info(self, image_bytes):
        pil  = _decode_image(image_bytes)
        face = self._detect_face(pil)
        if not face:
            return {"detected": False}
        w, h = pil.size
        n = face["bbox_norm"]
        return {
            "detected": True, "confidence": face["confidence"],
            "bbox_normalized": {k: n[k] for k in ("x", "y", "w", "h")},
            "bbox_pixels": {
                "x": int(n["x"]*w), "y": int(n["y"]*h),
                "w": int(n["w"]*w), "h": int(n["h"]*h),
            },
        }

    # ── Background removal ────────────────────────────────────────────────────

    def _remove_background(self, pil: Image.Image) -> Image.Image:
        # Cap large images to avoid RAM crashes
        max_dim = 2048
        if max(pil.size) > max_dim:
            pil = pil.copy()
            pil.thumbnail((max_dim, max_dim), Image.LANCZOS)

        if self._engine == "birefnet" and self._birefnet_model is not None:
            return self._bg_birefnet(pil)
        if self._engine == "carvekit" and self._carvekit_iface is not None:
            return self._bg_carvekit(pil)
        return self._bg_rembg(pil)

    def _bg_birefnet(self, pil: Image.Image) -> Image.Image:
        import torch
        ow, oh = pil.size
        rgb = pil.convert("RGB")
        inp = self._birefnet_transform(rgb).unsqueeze(0).to(self._birefnet_device)
        with torch.no_grad():
            mask = self._birefnet_model(inp)[-1].sigmoid().cpu()[0, 0].numpy()
        mask_u8 = (mask * 255).astype(np.uint8)
        mask_u8 = cv2.resize(mask_u8, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
        # Light threshold to remove faint background halos
        _, mask_u8 = cv2.threshold(mask_u8, 120, 255, cv2.THRESH_TOZERO)
        # Single elliptical erode + Gaussian blur for smooth edges
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_u8 = cv2.erode(mask_u8, kernel, iterations=1)
        mask_u8 = cv2.GaussianBlur(mask_u8, (5, 5), 0)
        out = rgb.convert("RGBA")
        out.putalpha(Image.fromarray(mask_u8, "L"))
        return out

    def _bg_carvekit(self, pil: Image.Image) -> Image.Image:
        results = self._carvekit_iface([pil.convert("RGB")])
        return results[0].convert("RGBA")

    def _bg_rembg(self, pil: Image.Image) -> Image.Image:
        """rembg with OpenCV CLAHE preprocessing for stubborn drop shadows."""
        from rembg import remove
        import io
        import cv2
        import numpy as np

        # 1. Convert PIL image to OpenCV format
        open_cv_image = np.array(pil)
        open_cv_image = open_cv_image[:, :, ::-1].copy() # RGB to BGR

        # 2. Convert to LAB color space to isolate the lighting/luminance (L channel)
        lab = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 3. Apply CLAHE to force a sharp contrast line between the neck and the wall shadow
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)

        # 4. Merge back together and convert to PIL for the AI
        limg = cv2.merge((cl, a, b))
        enhanced_cv = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        enhanced_cv = cv2.cvtColor(enhanced_cv, cv2.COLOR_BGR2RGB)
        enhanced_pil = Image.fromarray(enhanced_cv)

        # 5. Ask the AI to generate the mask using the CLAHE-enhanced image
        buf = io.BytesIO()
        enhanced_pil.save(buf, "PNG")

        mask_data = remove(
            buf.getvalue(), 
            session=self._rembg_session,
            only_mask=True,  # Return only the black/white mask
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=110, # Keep our stable threshold
            alpha_matting_erode_size=22,
        )

        # 6. Apply the perfect mask to your ORIGINAL, unedited photo
        mask_pil = Image.open(io.BytesIO(mask_data)).convert("L")
        if mask_pil.size != pil.size:
            mask_pil = mask_pil.resize(pil.size, Image.LANCZOS)

        out = pil.copy().convert("RGBA")
        out.putalpha(mask_pil)
        return out

    # ── Face detection ────────────────────────────────────────────────────────

    def _detect_face(self, pil: Image.Image) -> dict | None:
        rgb = np.array(pil.convert("RGB"))

        if self._use_legacy_mp:
            res = self._face_detector.process(rgb)
            if not res.detections:
                logger.warning("No face detected.")
                return None
            best = max(res.detections, key=lambda d: d.score[0])
            bb   = best.location_data.relative_bounding_box
            logger.info(f"Face detected (MediaPipe): conf={best.score[0]:.2f}")
            return {
                "confidence": float(best.score[0]),
                "bbox_norm": {
                    "x": max(0.0, bb.xmin), "y": max(0.0, bb.ymin),
                    "w": bb.width,          "h": bb.height,
                },
            }
        else:
            gray  = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            faces = self._face_detector.detectMultiScale(gray, 1.1, 4)
            if len(faces) == 0:
                logger.warning("No face detected (Haar Cascade).")
                return None
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            ih, iw = rgb.shape[:2]
            logger.info(f"Face detected (Haar Cascade): {w}×{h}px")
            return {
                "confidence": 1.0,
                "bbox_norm": {"x": x/iw, "y": y/ih, "w": w/iw, "h": h/ih},
            }