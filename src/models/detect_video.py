# src/models/detect_video.py
import cv2
import logging
from PIL import Image
try:
    from src.models.detect_image_fast import predict_fast
except ImportError:
    pass

logger = logging.getLogger(__name__)

def process_video(file_path: str, num_frames: int = 10) -> dict:
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return {"label": "unknown", "confidence": 0.0, "consistency_note": "Failed to open video file."}
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames < 5:
        cap.release()
        return {"label": "unknown", "confidence": 0.0, "consistency_note": "Video too short (less than 5 frames)"}
        
    frames_to_sample = max(1, min(num_frames, total_frames))
    interval = total_frames // frames_to_sample
    
    fake_votes = 0
    total_confidence = 0.0
    valid_frames = 0
    
    for i in range(frames_to_sample):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * interval)
        ret, frame = cap.read()
        if not ret:
            continue
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        
        res = predict_fast(pil_img)
        if res['label'] == 'fake':
            fake_votes += 1
        total_confidence += res['confidence']
        valid_frames += 1
        
    cap.release()
    
    if valid_frames == 0:
        return {"label": "unknown", "confidence": 0.0, "consistency_note": "Failed to extract any valid frames."}
        
    avg_conf = total_confidence / valid_frames
    is_fake = (fake_votes / valid_frames) >= 0.5
    
    label = "fake" if is_fake else "real"
    note = f"{fake_votes}/{valid_frames} frames flagged as fake."
    
    return {"label": label, "confidence": avg_conf, "consistency_note": note}
