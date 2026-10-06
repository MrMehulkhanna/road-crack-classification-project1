"""
Classify one image as crack / no crack with the fine-tuned ResNet18.

Run:   python predict.py data/Positive/00009.jpg
"""
import sys

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = ["Negative (no crack)", "Positive (crack)"]   # ImageFolder sorts folders A-Z

model = models.resnet18()
model.fc = nn.Linear(512, 2)
model.load_state_dict(torch.load("results/resnet18_finetuned.pt", map_location="cpu"))
model.eval()

transform = transforms.Compose([                         # same as in training
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

image = transform(Image.open(sys.argv[1]).convert("RGB")).unsqueeze(0)   # 1x3x224x224
with torch.no_grad():
    probs = torch.softmax(model(image), dim=1)[0]        # logits -> probabilities
for name, p in zip(CLASSES, probs):
    print(f"{name:22s} {100 * p:.1f}%")
print("Prediction:", CLASSES[probs.argmax()])
