# app.py
# FastAPI service for casting defect detection
# Run with: uvicorn app:app --reload
# Then open: http://127.0.0.1:8000/docs to test it in your browser

import torch
import torch.nn as nn
from torchvision import transforms, models
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
import io

# ============================================================
# Load the model once, when the server starts (not per-request)
# ============================================================
device = torch.device("cpu")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("resnet18_transfer.pth", map_location=device))
model = model.to(device)
model.eval()

class_names = ["def_front", "ok_front"]  # must match the order from training

# Same preprocessing as training — this MUST match exactly, or predictions will be wrong
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

# ============================================================
# Create the FastAPI app
# ============================================================
app = FastAPI(title="Casting Defect Detection API")


@app.get("/")
def root():
    return FileResponse("static/index.html")

# Serves any other files inside the static/ folder if needed later (e.g. images, CSS)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read the uploaded image file into memory
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Apply the same preprocessing used during training
    input_tensor = transform(image).unsqueeze(0).to(device)  # unsqueeze adds a "batch of 1" dimension

    # Run the model — no gradient tracking needed, we're not training
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]  # convert raw scores to 0-1 confidence
        predicted_idx = torch.argmax(probabilities).item()

    return {
        "prediction": class_names[predicted_idx],
        "confidence": round(probabilities[predicted_idx].item(), 4),
        "def_front_probability": round(probabilities[0].item(), 4),
        "ok_front_probability": round(probabilities[1].item(), 4),
    }