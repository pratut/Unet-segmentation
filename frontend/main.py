import streamlit as st
import requests
from PIL import Image
import numpy as np
import io 
import base64

st.title("VOC Segmentation App")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Show uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=700)

    if st.button("Predict"):
        uploaded_file.seek(0)
        files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
        response = requests.post("http://localhost:8000/predict", files=files)

        if response.status_code == 200:
            data = response.json()
            
            # Decode base64 image
            mask_bytes = base64.b64decode(data["mask"])
            mask_image = Image.open(io.BytesIO(mask_bytes))
            st.image(mask_image, caption="Predicted Segmentation", width=700)
            
            # Display detected classes
            st.write("Detected Classes:", data["classes"])
        else:
            st.error(f"Prediction failed: {response.status_code}")