from detectors import DeepfakeAudioDetector, DeepfakeVisionDetector, DeepfakeTextDetector, PhishingDetector, SightengineDetector
import os
import requests
import time
import mimetypes
import json
import asyncio
import functools
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form

from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import warnings
from dotenv import load_dotenv

# Global Warning Filters
warnings.filterwarnings("ignore")
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass


# Load environment variables
load_dotenv()

# Configure FastAPI
app = FastAPI(title="TruthLens AI Core Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



class DetectionRequest(BaseModel):
    fileUrl: Optional[str] = None
    url: Optional[str] = None
    detectionMode: Optional[str] = None


# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_TMP_DIR = os.path.join(SCRIPT_DIR, "tmp")
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)

AUDIO_MODEL_PATH = os.path.join(SCRIPT_DIR, "audio-model")
VISION_MODEL_PATH = os.path.join(
    SCRIPT_DIR, "vision-model/deepfake_face_detector.pth")
_onnx_path = os.path.join(SCRIPT_DIR, "vision-model/yolov8n-face.onnx")
_pt_path = os.path.join(SCRIPT_DIR, "vision-model/yolov8n-face.pt")
VISION_FACE_DETECTOR_PATH = _onnx_path if os.path.exists(_onnx_path) else _pt_path

TEXT_MODEL_PATH = os.path.join(
    SCRIPT_DIR, "text-model/logistic_regression_model.pkl")
TEXT_VECTORIZER_PATH = os.path.join(
    SCRIPT_DIR, "text-model/tfidf_vectorizer.pkl")

def download_models_if_missing(target="all"):
    """Ensure heavy model weights are downloaded from Hugging Face if not present."""
    try:
        from huggingface_hub import hf_hub_download
        repo_id = "Iloriayomide/Deepfakedetection-models"
        
        if target in ["all", "vision"]:
            vision_classifier = os.path.join(SCRIPT_DIR, "vision-model/deepfake_face_detector.pth")
            if not os.path.exists(vision_classifier):
                print("[+] Downloading vision classifier from Hugging Face...")
                os.makedirs(os.path.dirname(vision_classifier), exist_ok=True)
                hf_hub_download(repo_id=repo_id, filename="vision-model/deepfake_face_detector.pth", local_dir=SCRIPT_DIR)
                
            vision_face = os.path.join(SCRIPT_DIR, "vision-model/yolov8n-face.onnx")
            if not os.path.exists(vision_face):
                print("[+] Downloading face detector ONNX model from Hugging Face...")
                os.makedirs(os.path.dirname(vision_face), exist_ok=True)
                hf_hub_download(repo_id=repo_id, filename="vision-model/yolov8n-face.onnx", local_dir=SCRIPT_DIR)

        if target in ["all", "audio"]:
            audio_safetensors = os.path.join(SCRIPT_DIR, "audio-model/model.safetensors")
            if not os.path.exists(audio_safetensors):
                print("[+] Downloading audio model files from Hugging Face...")
                os.makedirs(os.path.dirname(audio_safetensors), exist_ok=True)
                for fn in ["config.json", "model.safetensors", "preprocessor_config.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]:
                    hf_hub_download(repo_id=repo_id, filename=f"audio-model/{fn}", local_dir=SCRIPT_DIR)
    except Exception as e:
        print(f"[!] Warning: Model auto-downloader encountered an error: {e}")

# Singletons for Lazy Loading
_audio_model = None
_vision_model = None
_text_model = None
_sightengine = None

def get_audio_model():
    global _audio_model
    if _audio_model is None:
        try:
            download_models_if_missing("audio")
            _audio_model = DeepfakeAudioDetector(AUDIO_MODEL_PATH)
            print(" [+] Audio engine activated.")
        except Exception as e:
            print(f" [!] Audio engine load error: {e}")
    return _audio_model

def get_vision_model():
    global _vision_model
    if _vision_model is None:
        try:
            download_models_if_missing("vision")
            _vision_model = DeepfakeVisionDetector(VISION_MODEL_PATH, VISION_FACE_DETECTOR_PATH)
            print(" [+] Vision engine activated.")
        except Exception as e:
            print(f" [!] Vision engine load error: {e}")
    return _vision_model

def get_text_model():
    global _text_model
    if _text_model is None:
        try:
            _text_model = DeepfakeTextDetector(TEXT_MODEL_PATH, TEXT_VECTORIZER_PATH)
            print(" [+] Text engine activated.")
        except Exception as e:
            print(f" [!] Text engine load error: {e}")
    return _text_model

def get_sightengine():
    global _sightengine
    if _sightengine is None:
        api_user = os.getenv("SIGHTENGINE_API_USER")
        api_secret = os.getenv("SIGHTENGINE_API_SECRET")
        if api_user and api_secret:
            try:
                _sightengine = SightengineDetector(api_user, api_secret)
                print(" [+] Sightengine Cloud engine activated.")
            except Exception as e:
                print(f" [!] Sightengine init error: {e}")
    return _sightengine


@app.get("/")
@app.get("/health")
def health_check():
    return {"status": "ok", "service": "TruthLens AI Core Engine"}


async def run_in_executor(func, *args):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args))


import base64

class DataUrlResponse:
    def __init__(self, content: bytes, mime_type: str):
        self.content = content
        self.headers = {"Content-Type": mime_type}
        try:
            self.text = content.decode("utf-8")
        except Exception:
            self.text = ""

def download_asset(url: str):
    print(f"[*] [DOWNLOAD] Fetching asset: {url[:60]}...")
    if url.startswith("data:"):
        try:
            header, encoded = url.split(",", 1)
            mime_type = header.split(";")[0].replace("data:", "")
            content = base64.b64decode(encoded)
            return DataUrlResponse(content, mime_type)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid Data URL format: {e}")
            
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=30)
    if response.status_code != 200:
        raise HTTPException(
            status_code=400, detail="Failed to download asset.")
    return response



@app.post("/predict-council")
async def predict_council(
    request: Request,
    file: Optional[UploadFile] = File(None),
    fileUrl: Optional[str] = Form(None),
    url: Optional[str] = Form(None),
    detectionMode: Optional[str] = Form(None)
):
    """Primary routing engine for cross-modal detection (supports direct multipart upload & JSON)."""
    start_time = time.time()
    mode = detectionMode
    target_url = fileUrl or url
    file_bytes = b""
    mime_type = ""
    text_content = ""

    content_type = request.headers.get("content-type", "")

    # Parse JSON if request sent application/json
    if "application/json" in content_type:
        try:
            body = await request.json()
            target_url = body.get("fileUrl") or body.get("url") or target_url
            mode = body.get("detectionMode") or mode
        except Exception:
            pass

    tmp_name = ""
    if file:
        file_name = file.filename or "upload"
        mime_type = file.content_type or ""
        file_bytes = await file.read()
        ext = os.path.splitext(file_name)[1] or mimetypes.guess_extension(mime_type) or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=ext, dir=LOCAL_TMP_DIR, delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(file_bytes)
        try:
            text_content = file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            pass
    elif target_url:
        asset_response = await run_in_executor(download_asset, target_url)
        mime_type = asset_response.headers.get("Content-Type", "")
        file_bytes = asset_response.content
        text_content = getattr(asset_response, "text", "") or file_bytes.decode("utf-8", errors="ignore")
        ext = mimetypes.guess_extension(mime_type) or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=ext, dir=LOCAL_TMP_DIR, delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(file_bytes)
    else:
        raise HTTPException(status_code=400, detail="Either file upload or fileUrl must be provided.")

    if not mode:
        if mime_type.startswith("audio/"): mode = "audio"
        elif mime_type.startswith("video/"): mode = "video"
        elif mime_type.startswith("image/"): mode = "image"
        else: mode = "image"

    try:
        report = {"is_synthetic": False, "status": "Authentic",
                  "confidence_score": 0, "rationale": "Unknown"}

        audio_model_inst = get_audio_model()
        vision_model_inst = get_vision_model()
        text_model_inst = get_text_model()
        sightengine_inst = get_sightengine()

        if mode == "text":
            if text_model_inst:
                label, confidence = await run_in_executor(text_model_inst.predict, text_content)
                is_fake = label == "AI-Generated"
                report = {
                    "is_synthetic": is_fake,
                    "status": "Manipulated" if is_fake else "Authentic",
                    "confidence_score": confidence,
                    "rationale": "Local Text Analysis"
                }
            else:
                raise HTTPException(status_code=500, detail="Text model not loaded.")

        elif mode == "audio" or (mime_type and mime_type.startswith("audio/")):
            if audio_model_inst:
                label, confidence = await run_in_executor(audio_model_inst.predict, file_bytes)
                is_fake = label.lower() in ["manipulated", "synthetic", "ai-generated"]
                report = {
                    "is_synthetic": is_fake,
                    "status": "Manipulated" if is_fake else "Authentic",
                    "confidence_score": confidence,
                    "rationale": "Local Audio Analysis"
                }

            if sightengine_inst:
                s_label, s_conf = await run_in_executor(sightengine_inst.predict_audio, file_bytes)
                if s_label != "Error":
                    report = {
                        "is_synthetic": s_label == "Synthetic",
                        "status": "Manipulated" if s_label == "Synthetic" else "Authentic",
                        "confidence_score": s_conf,
                        "rationale": "Sightengine AI Speech Analysis"
                    }

        elif mode == "video" or (mime_type and mime_type.startswith("video/")):
            if vision_model_inst:
                label, confidence = await run_in_executor(vision_model_inst.predict_video, tmp_name)
                is_fake = label.lower() in ["fake", "manipulated"]
                report = {
                    "is_synthetic": is_fake,
                    "status": "Manipulated" if is_fake else "Authentic",
                    "confidence_score": confidence,
                    "rationale": "Local Vision Analysis"
                }

            if sightengine_inst:
                s_label, s_conf = await run_in_executor(sightengine_inst.predict_video, tmp_name)
                if s_label != "Error":
                    report = {
                        "is_synthetic": s_label == "Synthetic",
                        "status": "Manipulated" if s_label == "Synthetic" else "Authentic",
                        "confidence_score": s_conf,
                        "rationale": "Sightengine AI Video Analysis"
                    }

        else:  # Default to Image
            if vision_model_inst:
                label, confidence = await run_in_executor(vision_model_inst.predict_image, tmp_name)
                is_fake = label.lower() in ["fake", "manipulated", "synthetic"]
                report = {
                    "is_synthetic": is_fake,
                    "status": "Manipulated" if is_fake else "Authentic",
                    "confidence_score": confidence,
                    "rationale": "Local Vision Analysis"
                }

            if sightengine_inst:
                s_label, s_conf = await run_in_executor(sightengine_inst.predict_image, tmp_name)
                if s_label != "Error":
                    report = {
                        "is_synthetic": s_label == "Synthetic",
                        "status": "Manipulated" if s_label == "Synthetic" else "Authentic",
                        "confidence_score": s_conf,
                        "rationale": "Sightengine AI Image Analysis"
                    }

        duration = round(time.time() - start_time, 2)
        report["analysis_duration"] = duration
        print(f"[COMPLETE] Result: {report['status']} in {duration}s")
        return report

    finally:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
