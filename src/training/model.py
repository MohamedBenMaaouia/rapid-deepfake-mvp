import torch
import torch.nn as nn
import timm

class CustomDeepfakeModel(nn.Module):
    def __init__(self, model_type: str = 'fast'):
        super().__init__()
        
        # Model A - Fast (EfficientNet B0)
        # Model B - Strong (EfficientNet B2)
        backbone_name = 'tf_efficientnet_b0' if model_type == 'fast' else 'tf_efficientnet_b2'
        
        # We use timm to create the backbone. pretrained=True loads ImageNet weights.
        # num_classes=1 because we process binary classification (fake/real probability)
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=1)

    def forward(self, x):
        # The output is a single logit representing the probability of the positive class (i.e. 'fake')
        return self.backbone(x)
