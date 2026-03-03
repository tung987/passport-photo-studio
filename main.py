import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import PASSPORT_FORMATS
from processor import PassportProcessor
from schemas import ProcessRequest, FaceDetectionResult


app = FastAPI(title="Passport Photo Studio")

# Enable CORS for the frontend (index.html)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)



# Initialize the AI processor
processor = PassportProcessor()

@app.on_event("startup")
async def startup_event():
    await processor.initialize()

@app.get("/health")
async def health():
    return {"status": "ok", "models_ready": processor.ready}

@app.get("/formats")
async def get_formats():
    return [
        {"name": k, "country": v["country"], "width_mm": v["w"], "height_mm": v["h"]}
        for k, v in PASSPORT_FORMATS.items()
    ]

@app.post("/process")
async def process_photo(
    file: UploadFile = File(...),
    format: str = Form("EU"),
    bg_color: str = Form("#ffffff"),
    dpi: int = Form(300),
    output_type: str = Form("jpeg")
):
    try:
        contents = await file.read()
        image_data, meta = await processor.process(
            contents, format, bg_color, dpi, output_type
        )
        
        media_type = f"image/{output_type}"
        headers = {
            "X-Passport-Width-px": str(meta["width_px"]),
            "X-Passport-Height-px": str(meta["height_px"]),
            "X-Passport-DPI": str(meta["dpi"]),
            "X-Face-Detected": str(meta["face_detected"]).lower(),
            "X-Format": meta["format"]
        }
        return Response(content=image_data, media_type=media_type, headers=headers)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/remove-background")
async def remove_bg(
    file: UploadFile = File(...),
    bg_color: str = Form("transparent")
):
    contents = await file.read()
    image_data = await processor.remove_bg_only(contents, bg_color)
    return Response(content=image_data, media_type="image/png")
    
# This tells FastAPI to serve any file in your project folder as a static file
app.mount("/", StaticFiles(directory=".", html=True), name="static")