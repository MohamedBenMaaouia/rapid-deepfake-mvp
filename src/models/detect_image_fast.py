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

fast_transform = A.Compose([
    A.Resize(128, 128),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])

fast_model = None

def init_model(model_path='model_A.pth'):
    global fast_model
    try:
        if os.path.exists(model_path):
            fast_model = CustomDeepfakeModel(model_type='fast')
            fast_model.load_state_dict(torch.load(model_path, map_location=device))
            fast_model.to(device)
            fast_model.eval()
            logger.info("Successfully loaded custom fast model (Model A).")
        else:
            logger.warning(f"File {model_path} not found. Please train Model A first.")
            fast_model = "DUMMY"
    except Exception as e:
        logger.error(f"Failed to load fast model: {e}")
        fast_model = "DUMMY"

init_model()

def predict_fast(image: Image.Image) -> dict:
    if fast_model == "DUMMY" or fast_model is None:
        logger.warning("Fast model pipeline is returning dummy data (model missing).")
        import random
        is_fake = random.choice([True, False])
        return {"label": "fake" if is_fake else "real", "confidence": random.uniform(0.6, 0.99)}

    try:
        image_np = np.array(image.convert("RGB"))
        transformed = fast_transform(image=image_np)
        img_tensor = transformed['image'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = fast_model(img_tensor).squeeze()
            fake_prob = torch.sigmoid(output).item()
            
        if fake_prob > 0.5:
            label = 'fake'
            confidence = fake_prob
        else:
            label = 'real'
            confidence = 1.0 - fake_prob
            
        logger.info(f"[Model A Output] Logit: {output:.3f} | Fake Prob: {fake_prob:.3f} | Label: {label}")
        return {"label": label, "confidence": float(confidence)}
        
    except Exception as e:
        logger.error(f"Error during fast prediction: {e}")
        return {"label": "unknown", "confidence": 0.0}
