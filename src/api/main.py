import os
import shutil
import uuid
import logging
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from src.pipeline.agent_pipeline import run_agentic_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Rapid Deepfake MVP")

os.makedirs("temp_uploads", exist_ok=True)

@app.post("/analyze")
async def analyze_media(
    file: UploadFile = File(...),
    intent: str = Form("quick")
):
    file_ext = os.path.splitext(file.filename)[1]
    temp_path = f"temp_uploads/{uuid.uuid4().hex}{file_ext}"
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    is_video = file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    
    try:
        result = run_agentic_pipeline(temp_path, is_video=is_video, intent=intent)
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    return JSONResponse(content=result)
