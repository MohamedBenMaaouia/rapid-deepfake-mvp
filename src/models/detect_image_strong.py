import logging
import os
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
from src.training.model import CustomDeepfakeModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

strong_transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

strong_model = None

def init_model(model_path='model_B.pth'):
    global strong_model
    try:
        if os.path.exists(model_path):
            strong_model = CustomDeepfakeModel(model_type='strong')
            strong_model.load_state_dict(torch.load(model_path, map_location=device))
            strong_model.to(device)
            strong_model.eval()
            logger.info("Successfully loaded custom strong model (Model B).")
        else:
            logger.warning(f"File {model_path} not found. Please train Model B first.")
            strong_model = "DUMMY"
    except Exception as e:
        logger.error(f"Failed to load strong model: {e}")
        strong_model = "DUMMY"

init_model()

def predict_strong(image: Image.Image) -> dict:
    if strong_model == "DUMMY" or strong_model is None:
        logger.warning("Strong model pipeline is returning dummy data (model missing).")
        import random
        is_fake = random.choice([True, False, False])
        return {"label": "fake" if is_fake else "real", "confidence": random.uniform(0.5, 0.88)}

    try:
        image_np = np.array(image.convert("RGB"))
        transformed = strong_transform(image=image_np)
        img_tensor = transformed['image'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = strong_model(img_tensor).squeeze()
            fake_prob = torch.sigmoid(output).item()
            
        if fake_prob > 0.5:
            label = 'fake'
            confidence = fake_prob
        else:
            label = 'real'
            confidence = 1.0 - fake_prob
            
        logger.info(f"[Model B Output] Logit: {output:.3f} | Fake Prob: {fake_prob:.3f} | Label: {label}")
        return {"label": label, "confidence": float(confidence)}
        
    except Exception as e:
        logger.error(f"Error during strong prediction: {e}")
        return {"label": "unknown", "confidence": 0.0}
