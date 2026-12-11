import torch
import torch.nn as nn
from torchvision.models import resnet50, vit_h_14, vit_b_16, vit_l_16

class ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.resnet = resnet50(pretrained=True)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
        
    def forward(self, x):
        x = self.resnet.fc(x)
        return x
    
class VisionTransformer(nn.Module):
    def __int__(self):
        super().__init__()
        pass
    
    def forward(self, x):
        pass