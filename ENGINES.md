# Background Removal Engine Guide

## Quick comparison

| Engine | Hair quality | Setup | Model size | Speed (CPU) |
|---|---|---|---|---|
| **BiRefNet** ⭐ | ★★★★★ | `pip install torch transformers` | ~200 MB | ~3–5s |
| **Carvekit** | ★★★★☆ | `pip install carvekit ...` | ~300 MB | ~5–8s |
| **rembg** | ★★☆☆☆ | `pip install rembg` | ~170 MB | ~2–3s |

---

## Engine A: BiRefNet (Recommended)

**Bilateral Reference Network** — SOTA 2024, published in CAAI AIR journal.
Processes images in both global→local and local→global passes, giving it
exceptional accuracy on fine structures like individual hair strands.

```
BG_ENGINE = "birefnet"
BIREFNET_MODEL = "ZhengPeng7/BiRefNet-portrait"
```

Install:
```bash
pip install torch torchvision transformers huggingface_hub
```

Model variants you can swap into `BIREFNET_MODEL`:
- `ZhengPeng7/BiRefNet-portrait` — tuned for human portraits ← best for passports
- `ZhengPeng7/BiRefNet-matting`  — specialised alpha matting, near-Photoshop quality
- `ZhengPeng7/BiRefNet`          — general purpose
- `ZhengPeng7/BiRefNet_lite`     — faster, smaller, slightly lower quality

---

## Engine B: Carvekit

**U2Net + FBA Neural Matting** — uses a dedicated `hairs-like` object type
that triggers a two-stage pipeline: first segmenting the person, then running
FBA Matting specifically on the detected edge regions.

```
BG_ENGINE = "carvekit"
CARVEKIT_OBJECT_TYPE = "hairs-like"
CARVEKIT_SEG_NET = "tracer_b7"
```

Install:
```bash
pip install carvekit --extra-index-url https://download.pytorch.org/whl/cpu
```

---

## Engine C: rembg (Fallback)

Lightweight, easiest to install. Even with rembg we use the `birefnet-portrait`
model (much better than the old `u2net_human_seg`).

```
BG_ENGINE = "rembg"
REMBG_MODEL = "birefnet-portrait"
```

Install:
```bash
pip install rembg
```

---

## Post-processing: Foreground Refinement

All engines benefit from the **Fast Foreground Colour Estimation** step
(blur fusion technique by Marco Forte / PhotoRoom). This is enabled by default:

```python
FOREGROUND_REFINEMENT = True
FOREGROUND_REFINEMENT_RADIUS = 90
```

What it does: after the AI produces a hard alpha mask, some edge pixels will
have the wrong colour (blended with the original background). The blur fusion
step estimates the true foreground colour at each soft-edge pixel by analysing
nearby pixels, producing natural-looking hair colour even on a new background.

Increase `FOREGROUND_REFINEMENT_RADIUS` for stronger smoothing on very fine hair.
