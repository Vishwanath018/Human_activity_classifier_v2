import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES

def build_model():
    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(input_features, NUM_CLASSES)
    )

    return model
