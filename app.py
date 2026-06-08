import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("digit_model.h5")

# Title
st.title("Handwritten Digit Recognition")

st.write("Draw a digit below")

# Canvas
canvas_result = st_canvas(
    fill_color="white",
    stroke_width=5,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

# Predict button
if st.button("Predict"):

    if canvas_result.image_data is not None:

        # Get image from canvas
        img = canvas_result.image_data

        # Convert to PIL image
        img = Image.fromarray(img.astype("uint8"))

        # Convert to grayscale
        img = img.convert("L")

        # Convert to numpy
        img_array = np.array(img)

        # Threshold image
        img_array = np.where(img_array > 50, 255, 0)

        # Find bounding box
        coords = np.argwhere(img_array > 0)

        if len(coords) > 0:

            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0) + 1

            # Crop digit
            img_array = img_array[y0:y1, x0:x1]

            # Convert back to PIL
            img = Image.fromarray(img_array.astype("uint8"))

            # Add padding
            img = ImageOps.expand(img, border=20, fill=0)

            # Resize to MNIST size
            img = img.resize((28, 28))

            # Convert to numpy
            img_array = np.array(img)

            # Normalize
            img_array = img_array / 255.0

            # Reshape
            img_array = img_array.reshape(1, 28, 28, 1)

            # Predict
            prediction = model.predict(img_array)

            digit = np.argmax(prediction)

            # Confidence
            confidence = np.max(prediction) * 100

            # Show result
            st.success(f"Predicted Digit: {digit}")

            st.write(f"Confidence: {confidence:.2f}%")