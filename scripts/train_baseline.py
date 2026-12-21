# train_baseline.py
# Baseline CNN for Casting Defect Detection (PyTorch) — Local CPU version for VS Code

# ============================================================
# STEP 1: Imports
# ============================================================
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ============================================================
# STEP 2: Config
# ============================================================
# Update this to wherever you unzipped the dataset locally
DATASET_PATH = "casting_data/casting_data"
# Expected structure:
# data/casting_data/
#   train/
#     def_front/   (defective images)
#     ok_front/    (good images)
#   test/
#     def_front/
#     ok_front/

device = torch.device("cpu")  # no GPU available, using CPU
print(f"Using device: {device}")

IMAGE_SIZE = 64      # smaller than the Colab version (128) to keep CPU training reasonable
BATCH_SIZE = 32
EPOCHS = 5           # start small on CPU; increase once you confirm the loop works

# ============================================================
# STEP 3: Data loading + basic EDA
# ============================================================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(f"{DATASET_PATH}/train", transform=transform)
test_dataset = datasets.ImageFolder(f"{DATASET_PATH}/test", transform=transform)

print(f"Classes: {train_dataset.classes}")  # should show ['def_front', 'ok_front']
print(f"Train images: {len(train_dataset)}")
print(f"Test images: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Sanity-check a few sample images before training
images, labels = next(iter(train_loader))
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for i, ax in enumerate(axes):
    ax.imshow(images[i].permute(1, 2, 0))
    ax.set_title(train_dataset.classes[labels[i]])
    ax.axis("off")
plt.savefig("sample_images.png")  # saved to file since VS Code won't pop up a plot window by default
print("Sample images saved to sample_images.png — open it to check your data loaded correctly.")

# ============================================================
# STEP 4: Baseline CNN — simple, 3 conv layers
# ============================================================
class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * (IMAGE_SIZE // 8) * (IMAGE_SIZE // 8), 128)
        self.fc2 = nn.Linear(128, 2)  # 2 classes: defective / ok
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = BaselineCNN().to(device)

# ============================================================
# STEP 5: Training loop
# ============================================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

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
    # STEP 6: Evaluate on test set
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
    # STEP 7: Save the model
    # ============================================================
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/baseline_cnn.pth")
    print("Model saved to models/baseline_cnn.pth")
