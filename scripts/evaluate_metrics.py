# evaluate_metrics.py
# Detailed evaluation: precision, recall, F1, confusion matrix
# Run this AFTER train_transfer_learning.py has produced resnet18_transfer.pth

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# Config — must match what you used for training
# ============================================================
DATASET_PATH = "casting_data/casting_data"
IMAGE_SIZE = 128
BATCH_SIZE = 32
device = torch.device("cpu")

# ============================================================
# Load test data (same transform as training)
# ============================================================
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

test_dataset = datasets.ImageFolder(f"{DATASET_PATH}/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
class_names = test_dataset.classes  # ['def_front', 'ok_front']

# ============================================================
# Rebuild the model architecture, then load your saved weights
# ============================================================
model = models.resnet18(weights=None)  # we don't need pretrained weights again — loading our own
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/resnet18_transfer.pth", map_location=device))
model = model.to(device)
model.eval()

# ============================================================
# Run predictions on the whole test set, collect true vs predicted labels
# ============================================================
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# ============================================================
# Precision, Recall, F1 — the numbers that actually matter
# ============================================================
print("\n=== Classification Report ===")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

# ============================================================
# Confusion matrix — see exactly where mistakes happen
# ============================================================
cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix (rows=actual, columns=predicted):")
print(f"                predicted_{class_names[0]}  predicted_{class_names[1]}")
print(f"actual_{class_names[0]}      {cm[0][0]:>10}         {cm[0][1]:>10}")
print(f"actual_{class_names[1]}      {cm[1][0]:>10}         {cm[1][1]:>10}")

# Save a visual version too
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(class_names)
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black", fontsize=14)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("\nConfusion matrix image saved to confusion_matrix.png")
