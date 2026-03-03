"""
schemas.py — Pydantic request / response models
"""

from pydantic import BaseModel, Field, field_validator
import re


class FormatInfo(BaseModel):
    name: str
    country: str
    width_mm: int
    height_mm: int


class ProcessRequest(BaseModel):
    format: str = Field(default="EU", description="Passport format key")
    bg_color: str = Field(default="#ffffff", description="Hex background color")
    dpi: int = Field(default=300, description="Output DPI")
    output_type: str = Field(default="jpeg", description="jpeg or png")

    @field_validator("bg_color")
    @classmethod
    def validate_hex_color(cls, v: str) -> str:
        v = v.strip()
        if not re.match(r"^#[0-9a-fA-F]{6}$", v):
            raise ValueError(f"Invalid hex color: {v!r}. Use format #rrggbb.")
        return v.lower()

    @field_validator("dpi")
    @classmethod
    def validate_dpi(cls, v: int) -> int:
        if v not in (150, 300, 600):
            raise ValueError("DPI must be 150, 300, or 600.")
        return v

    @field_validator("output_type")
    @classmethod
    def validate_output_type(cls, v: str) -> str:
        if v not in ("jpeg", "png"):
            raise ValueError("output_type must be 'jpeg' or 'png'.")
        return v


class FaceDetectionResult(BaseModel):
    detected: bool
    confidence: float | None = None
    bbox_normalized: dict | None = None   # {x, y, w, h, cx, cy}
    bbox_pixels: dict | None = None       # {x, y, w, h} at original image size


class ProcessingMeta(BaseModel):
    format: str
    country: str
    width_mm: int
    height_mm: int
    width_px: int
    height_px: int
    dpi: int
    bg_color: str
    face_detected: bool
    face_confidence: float | None = None
