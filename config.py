"""
config.py — Passport formats and global settings
"""

# All dimensions in millimetres (width × height).
# Sources: ICAO Doc 9303, country immigration authority specs.
PASSPORT_FORMATS: dict[str, dict] = {
    "US": {
        "country": "United States",
        "emoji": "🇺🇸",
        "w": 51,
        "h": 51,
        "notes": "Square format. Head 25–35 mm tall.",
    },
    "EU": {
        "country": "Europe / Schengen",
        "emoji": "🇪🇺",
        "w": 35,
        "h": 45,
        "notes": "ICAO standard. Head 32–36 mm tall.",
    },
    "UK": {
        "country": "United Kingdom",
        "emoji": "🇬🇧",
        "w": 35,
        "h": 45,
        "notes": "Same as ICAO. Light grey or cream background.",
    },
    "HK": {
        "country": "Hong Kong SAR",
        "emoji": "🇭🇰",
        "w": 40,
        "h": 50,
        "notes": "HKSAR Immigration Dept. White background. Head 25–35 mm.",
    },
    "CN": {
        "country": "China",
        "emoji": "🇨🇳",
        "w": 33,
        "h": 48,
        "notes": "MPS standard. Light blue background.",
    },
    "CA": {
        "country": "Canada",
        "emoji": "🇨🇦",
        "w": 50,
        "h": 70,
        "notes": "White or light background.",
    },
    "IN": {
        "country": "India",
        "emoji": "🇮🇳",
        "w": 35,
        "h": 45,
        "notes": "White background. Head 25–35 mm.",
    },
    "JP": {
        "country": "Japan",
        "emoji": "🇯🇵",
        "w": 35,
        "h": 45,
        "notes": "White background.",
    },
    "AU": {
        "country": "Australia",
        "emoji": "🇦🇺",
        "w": 35,
        "h": 45,
        "notes": "White or off-white background.",
    },
    "BR": {
        "country": "Brazil",
        "emoji": "🇧🇷",
        "w": 40,
        "h": 50,
        "notes": "White background.",
    },
    "SG": {
        "country": "Singapore",
        "emoji": "🇸🇬",
        "w": 35,
        "h": 45,
        "notes": "White background.",
    },
    "DE": {
        "country": "Germany",
        "emoji": "🇩🇪",
        "w": 35,
        "h": 45,
        "notes": "Neutral grey or white background.",
    },
}

# ── Processing Defaults ───────────────────────────────────────────────────────

# ICAO recommended: face height occupies ~70–80 % of the image height
FACE_HEIGHT_RATIO = 0.72

# Extra headroom above the detected face bounding box (fraction of face height)
HEAD_PAD_TOP = 0.50       # accounts for hair / forehead above face detector box
HEAD_PAD_BOTTOM = 0.15    # chin area

# ── Background Removal Engine ─────────────────────────────────────────────────
#
# Three engines available — choose based on quality vs. setup complexity:
#
#  "birefnet"  ★ RECOMMENDED — BiRefNet via HuggingFace transformers
#               Current SOTA 2024 for hair & portraits.
#               Model: "ZhengPeng7/BiRefNet-portrait"   ← tuned for faces
#                      "ZhengPeng7/BiRefNet"             (general)
#                      "ZhengPeng7/BiRefNet-matting"     (alpha matting)
#               Download: ~200 MB on first run (cached in ~/.cache/huggingface/)
#               Requires: pip install transformers torch torchvision
#
#  "carvekit"  — Carvekit with FBA Neural Matting
#               Excellent for hair: U2Net segmentation + FBA matting post-process.
#               Has a dedicated `hairs-like` object_type for portraits.
#               Download: ~300 MB on first run
#               Requires: pip install carvekit --extra-index-url https://download.pytorch.org/whl/cpu
#
#  "rembg"     — rembg (lightest, easiest install, still decent with birefnet model)
#               Requires: pip install rembg
#
BG_ENGINE = "rembg"   # "birefnet" | "carvekit" | "rembg"

# BiRefNet settings (BG_ENGINE = "birefnet")
BIREFNET_MODEL = "ZhengPeng7/BiRefNet-matting"

# Carvekit settings (BG_ENGINE = "carvekit")
CARVEKIT_SEG_NET = "tracer_b7"       # "tracer_b7" or "u2net"
CARVEKIT_OBJECT_TYPE = "hairs-like"  # "hairs-like" or "object"

# rembg fallback (BG_ENGINE = "rembg")
REMBG_MODEL = "birefnet-portrait"    # much better than u2net for hair

# Post-processing: Fast Foreground Colour Estimation (blur fusion)
# Recovers anti-aliased edge colours after hard segmentation — greatly improves
# the look of fine hair strands against a new background. Adds ~80ms per image.
FOREGROUND_REFINEMENT = False
FOREGROUND_REFINEMENT_RADIUS = 15  # 50–150; higher = wider soft-edge zone

# Allowed output MIME types
ALLOWED_OUTPUT_TYPES = {"jpeg", "png"}

# Max uploaded file size (bytes)
MAX_FILE_SIZE = 20 * 1024 * 1024   # 20 MB

