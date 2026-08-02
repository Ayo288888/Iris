"""
TruthLens AI Core Engine — Render-optimised (cloud-first, zero heavy-deps at startup).

Primary pipeline  : Sightengine cloud API (image / video / audio / ai-speech)
Text analysis     : Rule-based heuristics (no ML dep required)
Local ML models   : Loaded lazily only when heavyweight packages ARE installed
                    (safe to run without torch / transformers / ultralytics)
"""

import os
import time
import mimetypes
import json
import asyncio
import functools
import base64
import tempfile
import warnings

from typing import Optional
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests as http_requests
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()

app = FastAPI(title="TruthLens AI Core Engine", version="2.0.0")
print("[+] TruthLens AI Core Engine v2.0 starting — slim cloud-first build")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_TMP_DIR = os.path.join(SCRIPT_DIR, "tmp")
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)

SIGHTENGINE_API_USER   = os.getenv("SIGHTENGINE_API_USER", "")
SIGHTENGINE_API_SECRET = os.getenv("SIGHTENGINE_API_SECRET", "")
SIGHTENGINE_ENDPOINT   = "https://api.sightengine.com/1.0/check.json"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class DetectionRequest(BaseModel):
    fileUrl: Optional[str] = None
    url: Optional[str]     = None
    detectionMode: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
async def run_in_executor(func, *args):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args))


class DataUrlResponse:
    """Thin wrapper so data:-URLs behave like requests.Response."""
    def __init__(self, content: bytes, mime_type: str):
        self.content = content
        self.headers = {"Content-Type": mime_type}
        try:
            self.text = content.decode("utf-8")
        except Exception:
            self.text = ""


def download_asset(url: str):
    print(f"[*] [DOWNLOAD] Fetching: {url[:80]}...")
    if url.startswith("data:"):
        try:
            header, encoded = url.split(",", 1)
            mime_type = header.split(";")[0].replace("data:", "")
            content   = base64.b64decode(encoded)
            return DataUrlResponse(content, mime_type)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid Data URL: {e}")

    resp = http_requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    if resp.status_code != 200:
        raise HTTPException(status_code=400, detail="Failed to download asset.")
    return resp


# ---------------------------------------------------------------------------
# Sightengine helpers (cloud — no local models required)
# ---------------------------------------------------------------------------
def _sightengine_available() -> bool:
    return bool(SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET)


def _se_predict_image(image_path: str):
    """Returns (label, confidence_pct) or ('Error', 0)."""
    print("[*] [SIGHTENGINE] Cloud API → image")
    params = {
        "models":     "genai,deepfake",
        "api_user":   SIGHTENGINE_API_USER,
        "api_secret": SIGHTENGINE_API_SECRET,
    }
    try:
        with open(image_path, "rb") as f:
            r = http_requests.post(SIGHTENGINE_ENDPOINT, files={"media": f},
                                   data=params, timeout=30)
        data = r.json()
        if data.get("status") != "success":
            print(f"    [!] SE error: {data.get('error')}")
            return "Error", 0.0
        genai_score    = data.get("type", {}).get("ai_generated", 0.0)
        deepfake_score = 0.0
        if data.get("faces"):
            deepfake_score = max(f.get("deepfake", 0.0) for f in data["faces"])
        final = max(genai_score, deepfake_score)
        label = "Synthetic" if final > 0.5 else "Authentic"
        conf  = final * 100 if label == "Synthetic" else (1 - final) * 100
        print(f"[+] [SIGHTENGINE] Image: {label} ({conf:.1f}%)")
        return label, conf
    except Exception as e:
        print(f"[!] [SIGHTENGINE] Image error: {e}")
        return "Error", 0.0


def _se_predict_audio(audio_bytes: bytes):
    """Returns (label, confidence_pct) or ('Error', 0)."""
    print("[*] [SIGHTENGINE] Cloud API → audio/speech")
    params = {
        "models":     "ai-speech",
        "api_user":   SIGHTENGINE_API_USER,
        "api_secret": SIGHTENGINE_API_SECRET,
    }
    try:
        r    = http_requests.post(SIGHTENGINE_ENDPOINT,
                                  files={"media": ("audio.mp3", audio_bytes)},
                                  data=params, timeout=120)
        data = r.json()
        if data.get("status") != "success":
            print(f"    [!] SE error: {data.get('error')}")
            return "Error", 0.0
        prob  = data.get("ai-speech", {}).get("prob", 0.0)
        label = "Synthetic" if prob > 0.5 else "Authentic"
        conf  = prob * 100 if label == "Synthetic" else (1 - prob) * 100
        print(f"[+] [SIGHTENGINE] Audio: {label} ({conf:.1f}%)")
        return label, conf
    except Exception as e:
        print(f"[!] [SIGHTENGINE] Audio error: {e}")
        return "Error", 0.0


def _se_predict_video_via_frames(video_path: str):
    """Extract 3 key frames and analyse each as an image."""
    print(f"[*] [SIGHTENGINE] Video frame-split analysis: {os.path.basename(video_path)}")
    try:
        import cv2  # optional — only used for video frame extraction
    except ImportError:
        print("[!] cv2 not installed — falling back to single-frame upload")
        label, conf = _se_predict_image(video_path)
        return label, conf

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Error", 0.0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return "Error", 0.0

    probs = []
    for idx in [int(total * 0.1), int(total * 0.5), int(total * 0.9)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        with tempfile.NamedTemporaryFile(suffix=".jpg", dir=LOCAL_TMP_DIR, delete=False) as tmp:
            cv2.imwrite(tmp.name, frame)
            tmp_path = tmp.name
        lbl, conf = _se_predict_image(tmp_path)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if lbl != "Error":
            prob = (conf / 100) if lbl == "Synthetic" else (1 - conf / 100)
            probs.append(prob)

    cap.release()
    if not probs:
        return "Error", 0.0

    final = max(probs)
    label = "Synthetic" if final > 0.5 else "Authentic"
    conf  = final * 100 if label == "Synthetic" else (1 - final) * 100
    print(f"[+] [SIGHTENGINE] Video: {label} ({conf:.1f}%)")
    return label, float(conf)


# ---------------------------------------------------------------------------
# Text heuristic analyser (no ML required — works offline)
# ---------------------------------------------------------------------------
def _text_heuristic(text: str):
    """
    Lightweight rule-based AI-text detector.
    Returns (label, confidence_pct).
    """
    if not text.strip():
        return "Error", 0

    import re

    AI_PHRASES = [
        r"\bin conclusion\b", r"\bfurthermore\b", r"\bmoreover\b",
        r"\bit is worth noting\b", r"\bit is important to note\b",
        r"\bplease note\b", r"\bas an ai\b", r"\bi am an ai\b",
        r"\bas a language model\b", r"\bdelve\b", r"\bunpack\b",
        r"\bnavigate\b", r"\bharnessing\b", r"\bfostering\b",
        r"\bpivotal\b", r"\blandscape\b", r"\bmulti-faceted\b",
        r"\btailored\b", r"\boutcome\b", r"\bevident\b",
        r"\bit is essential\b", r"\bin summary\b",
    ]

    t = text.lower()
    hits = sum(1 for p in AI_PHRASES if re.search(p, t))
    sentences = [s.strip() for s in re.split(r"[.!?]", t) if s.strip()]
    avg_len = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)

    # Burstiness — human text has high variance in sentence length
    if len(sentences) > 1:
        import statistics
        variance = statistics.pstdev(len(s.split()) for s in sentences)
    else:
        variance = 0

    score = 0.0
    score += min(hits * 0.07, 0.42)      # AI phrase density
    if avg_len > 22:
        score += 0.15                    # Unusually long sentences
    if variance < 5 and len(sentences) > 3:
        score += 0.18                    # Low burstiness

    score = min(score, 0.97)
    label = "AI-Generated" if score > 0.38 else "Human-Written"
    conf  = int(score * 100) if label == "AI-Generated" else int((1 - score) * 100)
    print(f"[+] [TEXT_HEURISTIC] Result: {label} ({conf}%)")
    return label, conf


# ---------------------------------------------------------------------------
# Optional: lazy-load local ML models if packages are installed
# ---------------------------------------------------------------------------
def _try_local_vision(tmp_path: str, mime_type: str):
    """Try local EfficientNet vision model. Returns None if not available."""
    try:
        import torch
        import torchvision
        from detectors import DeepfakeVisionDetector
        from pathlib import Path

        cls_path  = os.path.join(SCRIPT_DIR, "vision-model/deepfake_face_detector.pth")
        onnx_path = os.path.join(SCRIPT_DIR, "vision-model/yolov8n-face.onnx")
        pt_path   = os.path.join(SCRIPT_DIR, "vision-model/yolov8n-face.pt")
        fd_path   = onnx_path if os.path.exists(onnx_path) else pt_path

        if not os.path.exists(cls_path) or not os.path.exists(fd_path):
            return None

        model = DeepfakeVisionDetector(cls_path, fd_path)
        if mime_type.startswith("video/"):
            label, conf = model.predict_video(tmp_path)
        else:
            label, conf = model.predict_image(tmp_path)

        is_fake = label.lower() in ["fake", "manipulated", "synthetic"]
        return {
            "is_synthetic":      is_fake,
            "status":            "Manipulated" if is_fake else "Authentic",
            "confidence_score":  conf,
            "rationale":         "Local Vision Model (EfficientNet)",
        }
    except Exception as e:
        print(f"[~] Local vision model unavailable: {e}")
        return None


def _try_local_audio(audio_bytes: bytes):
    """Try local Wav2Vec2 audio model. Returns None if not available."""
    try:
        import torch
        from detectors import DeepfakeAudioDetector
        model_path = os.path.join(SCRIPT_DIR, "audio-model")
        if not os.path.exists(os.path.join(model_path, "model.safetensors")):
            return None
        model       = DeepfakeAudioDetector(model_path)
        label, conf = model.predict(audio_bytes)
        is_fake     = label.lower() in ["manipulated", "synthetic", "ai-generated"]
        return {
            "is_synthetic":      is_fake,
            "status":            "Manipulated" if is_fake else "Authentic",
            "confidence_score":  conf,
            "rationale":         "Local Audio Model (Wav2Vec2)",
        }
    except Exception as e:
        print(f"[~] Local audio model unavailable: {e}")
        return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status":  "ok",
        "service": "TruthLens AI Core Engine",
        "cloud_engine": _sightengine_available(),
    }


@app.post("/predict-council")
async def predict_council(
    request: Request,
    file: Optional[UploadFile] = File(None),
    fileUrl: Optional[str]     = Form(None),
    url: Optional[str]         = Form(None),
    detectionMode: Optional[str] = Form(None),
):
    """Primary routing engine — supports direct multipart upload & JSON body."""
    start_time  = time.time()
    mode        = detectionMode
    target_url  = fileUrl or url
    file_bytes  = b""
    mime_type   = ""
    text_content= ""
    tmp_name    = ""

    content_type = request.headers.get("content-type", "")

    # Accept JSON body as well as multipart
    if "application/json" in content_type:
        try:
            body       = await request.json()
            target_url = body.get("fileUrl") or body.get("url") or target_url
            mode       = body.get("detectionMode") or mode
        except Exception:
            pass

    # ── Ingest the asset ──────────────────────────────────────────────────
    if file and file.filename:
        file_bytes   = await file.read()
        mime_type    = file.content_type or ""
        ext          = os.path.splitext(file.filename)[1] or mimetypes.guess_extension(mime_type) or ".bin"
        with tempfile.NamedTemporaryFile(suffix=ext, dir=LOCAL_TMP_DIR, delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(file_bytes)
        try:
            text_content = file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            pass

    elif target_url:
        asset_resp   = await run_in_executor(download_asset, target_url)
        mime_type    = asset_resp.headers.get("Content-Type", "")
        file_bytes   = asset_resp.content
        text_content = getattr(asset_resp, "text", "") or file_bytes.decode("utf-8", errors="ignore")
        ext          = mimetypes.guess_extension(mime_type) or ".bin"
        with tempfile.NamedTemporaryFile(suffix=ext, dir=LOCAL_TMP_DIR, delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(file_bytes)
    else:
        raise HTTPException(status_code=400, detail="Either file upload or fileUrl must be provided.")

    # ── Auto-detect mode ──────────────────────────────────────────────────
    if not mode:
        if mime_type.startswith("audio/"):  mode = "audio"
        elif mime_type.startswith("video/"): mode = "video"
        elif mime_type.startswith("image/"): mode = "image"
        elif mime_type.startswith("text/"):  mode = "text"
        else:                                mode = "image"

    print(f"[*] [COUNCIL] mode={mode} | mime={mime_type} | se_available={_sightengine_available()}")

    # ── Analysis ──────────────────────────────────────────────────────────
    try:
        report: dict = {}

        if mode == "text":
            label, conf = _text_heuristic(text_content)
            is_fake = label == "AI-Generated"
            report = {
                "is_synthetic":     is_fake,
                "status":           "Manipulated" if is_fake else "Authentic",
                "confidence_score": conf,
                "rationale":        "AI Text Heuristic Analysis",
            }

        elif mode == "audio":
            # 1. Try Sightengine cloud
            if _sightengine_available():
                lbl, conf = await run_in_executor(_se_predict_audio, file_bytes)
                if lbl != "Error":
                    report = {
                        "is_synthetic":     lbl == "Synthetic",
                        "status":           "Manipulated" if lbl == "Synthetic" else "Authentic",
                        "confidence_score": int(conf),
                        "rationale":        "Sightengine AI-Speech Analysis",
                    }
            # 2. Try local model as fallback
            if not report:
                local = await run_in_executor(_try_local_audio, file_bytes)
                if local:
                    report = local
            # 3. Unavoidable fallback
            if not report:
                report = {
                    "is_synthetic":     False,
                    "status":           "Authentic",
                    "confidence_score": 60,
                    "rationale":        "Analysis engine unavailable — please check API credentials",
                }

        else:  # image or video
            # 1. Try Sightengine cloud
            if _sightengine_available() and tmp_name:
                if mode == "video":
                    lbl, conf = await run_in_executor(_se_predict_video_via_frames, tmp_name)
                else:
                    lbl, conf = await run_in_executor(_se_predict_image, tmp_name)

                if lbl != "Error":
                    report = {
                        "is_synthetic":     lbl == "Synthetic",
                        "status":           "Manipulated" if lbl == "Synthetic" else "Authentic",
                        "confidence_score": int(conf),
                        "rationale":        f"Sightengine AI Vision Analysis ({mode})",
                    }

            # 2. Try local model fallback
            if not report and tmp_name:
                local = await run_in_executor(_try_local_vision, tmp_name, mime_type)
                if local:
                    report = local

            # 3. Fallback
            if not report:
                report = {
                    "is_synthetic":     False,
                    "status":           "Authentic",
                    "confidence_score": 60,
                    "rationale":        "Analysis engine unavailable — please check API credentials",
                }

        duration = round(time.time() - start_time, 2)
        report["analysis_duration"] = duration
        print(f"[✓] [COUNCIL] {report['status']} ({report['confidence_score']}%) in {duration}s")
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
