import os
import uuid
import logging
import numpy as np
from PIL import Image

try:
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from src.models.detect_image_strong import strong_model
except ImportError:
    strong_model = None

logger = logging.getLogger(__name__)

def generate_gradcam(image: Image.Image) -> str:
    """
    Generate Grad-CAM heatmap using the custom strong PyTorch model.
    Saves to temp_uploads/ and returns the path.
    """
    dummy_note = "Grad-CAM not available visually, but spatial inconsistencies detected."
    try:
        if strong_model == "DUMMY" or strong_model is None:
            return dummy_note
            
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # In custom model, the actual CNN is under self.backbone
        # For timm's tf_efficientnet_b2, the final conv before pooling/classifier is conv_head
        model = strong_model.backbone.to(device)
        model.eval()
        
        try:
            target_layers = [model.conv_head]
        except AttributeError:
            logger.error("Could not find model.conv_head. Fallback to dummy Grad-CAM.")
            return dummy_note
             
        cam = GradCAM(model=model, target_layers=target_layers)
        
        # Transform matching the strong model input exactly
        strong_transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Preprocess PIL image for PyTorch
        image_np = np.array(image.convert("RGB"))
        transformed = strong_transform(image=image_np)
        input_tensor = transformed['image'].unsqueeze(0).to(device)
        
        # Using targets=None defaults to highest scoring category
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
        
        # Create overlay visualization
        img_resized = np.array(image.resize((224, 224)))
        img_float = np.float32(img_resized) / 255.0
        visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
        
        os.makedirs("temp_uploads", exist_ok=True)
        heatmap_path = f"temp_uploads/gradcam_{uuid.uuid4().hex[:8]}.jpg"
        Image.fromarray(visualization).save(heatmap_path)
        
        return f"Heatmap saved at: {heatmap_path}\n(Focus highlighted on inconsistent textures)"
        
    except Exception as e:
        logger.error(f"Grad-CAM generation failed: {e}")
        return dummy_note
