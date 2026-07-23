import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image

# Model loading (cached so it only runs once)
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v2()
    model.classifier[1] = nn.Linear(1280, 2)
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    return model, device

# Preprocessing (must match training pipeline exactly)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Inference
def predict(image: Image.Image, model, device):
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)[0]
    predicted_index = torch.argmax(probabilities).item()
    class_labels = ["fire", "no_fire"]
    return class_labels[predicted_index], probabilities[predicted_index].item()

# UI
st.title("Fire Detection")
st.write("Upload an image to detect whether fire is present.")

model, device = load_model()

uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    with st.spinner("Analyzing..."):
        label, confidence = predict(image, model, device)
    if label == "fire":
        st.error(f"FIRE DETECTED ({confidence*100:.1f}% confidence)")
    else:
        st.success(f"No Fire Detected ({confidence*100:.1f}% confidence)")
