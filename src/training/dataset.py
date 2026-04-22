import os
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir: str, model_type: str = 'fast', is_train: bool = True):
        self.root_dir = root_dir
        self.is_train = is_train
        self.model_type = model_type
        
        self.samples = []
        self.labels = []
        
        for label_name, label_idx in [('real', 0), ('fake', 1)]:
            target_dir = os.path.join(root_dir, label_name)
            if not os.path.isdir(target_dir):
                print(f"Warning: Route not found: {target_dir}")
                continue
                
            for fname in os.listdir(target_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append(os.path.join(target_dir, fname))
                    self.labels.append(label_idx)
                    
        # Define Transformations based on Model Type
        if model_type == 'fast':
            size = 128
            if is_train:
                self.transform = A.Compose([
                    A.Resize(size, size),
                    A.HorizontalFlip(p=0.5),
                    A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])
            else:
                self.transform = A.Compose([
                    A.Resize(size, size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])
                
        else:
            size = 224
            if is_train:
                self.transform = A.Compose([
                    A.Resize(size, size),
                    A.HorizontalFlip(p=0.5),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
                    A.GaussianBlur(blur_limit=(3, 7), p=0.2),
                    A.ImageCompression(quality_lower=50, quality_upper=100, p=0.3),
                    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
                    A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.2),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])
            else:
                self.transform = A.Compose([
                    A.Resize(size, size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert("RGB")
        import numpy as np
        image_np = np.array(image)
        
        augmented = self.transform(image=image_np)
        image_tensor = augmented['image']
        
        return image_tensor, label
