import base64
from fastapi import FastAPI, Header, HTTPException
from app.check_data import DetectionEngine
from pydantic import BaseModel

app = FastAPI()
detector = DetectionEngine()

class VoiceRequest(BaseModel):
    audioFormat: str
    audioBase64: str

@app.get("/")
def home():
    return {"message": "Voice Detection API is running"}

@app.post("/api/v1/detect")
async def detect_voice(request: VoiceRequest, x_api_key: str = Header(None)):
    if x_api_key != "ds_live_8f2a1c9e7b4d3f0a1c9e8f2a1c9e7b4d":
        raise HTTPException(status_code=401, detail="Invalid API Key")

    try:
        audio_bytes = base64.b64decode(request.audioBase64)

        label, score, language = detector.process_audio(audio_bytes)
        explanation = detector.explain(label, score)

        return {
            "status": "success",
            "language": language,
            "classification": label,
            "confidenceScore": score,
            "explanation": explanation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Error: {str(e)}")
