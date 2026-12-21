# train_transfer_learning.py
# Transfer Learning with ResNet18 for Casting Defect Detection — Local CPU version
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ============================================================
# Config
# ============================================================
DATASET_PATH = "casting_data/casting_data"  # same path you used before

device = torch.device("cpu")
print(f"Using device: {device}")

IMAGE_SIZE = 128     # ResNet expects reasonably sized images; 128 is a good CPU-friendly compromise
BATCH_SIZE = 32
EPOCHS = 5

# ============================================================
# Data loading
# ============================================================
# ResNet was trained on ImageNet, which normalizes images using these specific
# mean/std values. We must match this so the pretrained weights "make sense"
# for our images too.
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

train_dataset = datasets.ImageFolder(f"{DATASET_PATH}/train", transform=transform)
test_dataset = datasets.ImageFolder(f"{DATASET_PATH}/test", transform=transform)

print(f"Classes: {train_dataset.classes}")
print(f"Train images: {len(train_dataset)}")
print(f"Test images: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# Load pretrained ResNet18 and adapt it to our problem
# ============================================================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Freeze all the pretrained layers — we don't want to destroy what it already learned.
# We'll only train the final layer we add.
for param in model.parameters():
    param.requires_grad = False

# ResNet18's final layer normally outputs 1000 classes (ImageNet categories).
# We replace it with a new layer that outputs just 2 (defective / ok).
# This new layer starts untrained — this is the ONLY part that will learn.
model.fc = nn.Linear(model.fc.in_features, 2)

model = model.to(device)

# ============================================================
# Training setup
# ============================================================
criterion = nn.CrossEntropyLoss()
# Only the new final layer has requires_grad=True, so only it gets updated
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# ============================================================
# Training loop (same structure as your baseline)
# ============================================================
if __name__ == "__main__":
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {running_loss/len(train_loader):.4f} Train Acc: {train_acc:.2f}%")

    # ============================================================
    # Evaluate on test set
    # ============================================================
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    print(f"Test Accuracy: {test_acc:.2f}%")

    # ============================================================
    # Save the model
    # ============================================================
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/resnet18_transfer.pth")
    print("Model saved to models/resnet18_transfer.pth")
