import urllib.request
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

WEIGHTS_PATH = Path("best.pt")
WEIGHTS_URL = "YOUR_RELEASE_URL"

st.set_page_config(page_title="Explainable AI Dental Plaque Detector", layout="wide")
st.title("Explainable AI: Dental Plaque Detector")
st.write(
    "Visualizes both YOLOv8 detections and a **Grad-CAM activation heatmap** "
    "showing which regions the neural network focused on. "
    "*Educational prototype only — not a medical diagnosis.*"
)

@st.cache_resource
def load_model():
    if not WEIGHTS_PATH.exists():
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)
    return YOLO(str(WEIGHTS_PATH))

def generate_heatmap(model: YOLO, pil_image: Image.Image) -> np.ndarray:
    """Compute a lightweight activation heatmap from the last convolutional block."""
    img_rgb = np.array(pil_image.convert("RGB"))
    h, w, _ = img_rgb.shape

    # Resize & normalize to tensor (1, 3, 640, 640)
    img_resized = cv2.resize(img_rgb, (640, 640))
    tensor = (
        torch.from_numpy(img_resized)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0) / 255.0
    )
    tensor.requires_grad_(True)

    activations = {}
    gradients = {}

    # Hook the last backbone feature layer (index 9 = SPPF in YOLOv8)
    target_layer = model.model.model[9]

    def forward_hook(_module, _inp, out):
        activations["value"] = out
        out.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        preds = model.model(tensor)
        # Sum top predicted scores to backprop importance
        raw = preds[0] if isinstance(preds, (list, tuple)) else preds
        score = raw.abs().mean()
        model.model.zero_grad()
        score.backward()
    finally:
        handle.remove()

    act = activations["value"].detach()[0]      # (C, Hf, Wf)
    grad = gradients["value"].detach()[0]       # (C, Hf, Wf)
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = (weights * act).sum(dim=0).relu().cpu().numpy()

    # Normalize & overlay on original image
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.55, heatmap_rgb, 0.45, 0)
    return overlay

model = load_model()

conf = st.slider("Confidence Threshold", 0.05, 0.90, 0.25, 0.05)
uploaded = st.file_uploader("Upload a dental photo or X-ray", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    with st.spinner("Running detection and generating Grad-CAM heatmap..."):
        results = model.predict(source=image, conf=conf, verbose=False)
        annotated = results[0].plot()[..., ::-1]
        count = len(results[0].boxes) if results[0].boxes is not None else 0
        heatmap_overlay = generate_heatmap(model, image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(annotated, caption=f"Detections found: {count}", use_container_width=True)
    with col2:
        st.image(heatmap_overlay, caption="Grad-CAM Heatmap (red/yellow = high attention)", use_container_width=True)
