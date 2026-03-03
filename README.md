# 🛂 Passport Photo Studio — Local AI 🔒

A completely local, privacy-first API and pipeline for generating official passport and ID photos using state-of-the-art AI background removal. 

Instead of sending sensitive biometric data (your face) to cloud servers, this tool uses local AI models to auto-crop, align, and extract subjects onto pure white backgrounds that meet strict government immigration standards (e.g., Hong Kong 300DPI).

## ✨ Features
* **100% Local Processing:** No images are ever uploaded to the internet.
* **State-of-the-Art Matting:** Uses `rembg` paired with advanced models like `birefnet-portrait` to preserve natural hair details without "green-screen" stair-stepping.
* **Smart Auto-Cropping:** Automatically scales and pads the image to maintain strict passport headroom requirements.
* **Shadow-Blasting Preprocessor:** Includes an advanced OpenCV (CLAHE) pipeline to neutralize stubborn drop-shadows and optical illusions before the AI processes the image.
* **FastAPI Backend:** Easily integrate with frontends or test endpoints directly via the built-in Swagger UI.

## 🛠️ Prerequisites
* Python 3.10+
* Virtual Environment (Recommended)

## 📦 Installation

1. **Clone or Download the Repository:**
   ```bash
   git clone [https://github.com/yourusername/passport-photo-studio.git](https://github.com/yourusername/passport-photo-studio.git)
   cd passport-photo-studio

```

2. **Create and Activate a Virtual Environment:**
* **Windows:**
```bash
python -m venv venv
venv\Scripts\activate

```


* **Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate

```




3. **Install Dependencies:**
```bash
pip install -r requirements.txt

```


*(Note: The first time you run the server, it will automatically download the required AI model weights, which are approximately ~170MB-400MB).*

## 🚀 Usage

1. **Start the Local Server:**
```bash
python run.py

```


2. **Access the API:**
* Open your browser and go to: `http://127.0.0.1:8000`
* To test the API directly, visit the interactive docs: `http://127.0.0.1:8000/docs`



## ⚙️ Configuration (`config.py` & `processor.py`)

You can fine-tune the pipeline for different photos by tweaking these parameters:

* **Headroom Padding (`config.py`):** Increase `HEAD_PAD_TOP` (e.g., `0.50`) to give the subject more blank space above the crown of the head for official ID standards.
* **Alpha Matting Thresholds (`processor.py`):**
If the AI is leaving faint background shadows or cutting too much hair, adjust the `alpha_matting_background_threshold` (between `15` and `110`) and `alpha_matting_erode_size` to dial in the perfect scissor-cut edge.

## ⚠️ Important Note on Passport Photography

While this tool perfectly removes backgrounds and aligns photos, **human immigration officers may still reject photos with uneven facial lighting**.
For guaranteed results:

1. Face a window or a well-lit area during the daytime.
2. Ensure there are no harsh shadows on your actual face or neck.
3. Run the well-lit photo through this tool for a flawless white-background cutout.

## 📄 License

MIT License
