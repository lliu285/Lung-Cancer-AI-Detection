import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

cnn = tf.keras.models.load_model("cnn_model.keras")

def process_image(image):
    image = image.convert('RGB')
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0) # to add batch size input
    return img_array

st.title("Lung Cancer CNN Classifier")
st.write("Upload an image below and let the model predict if it's adenocarcinoma, squamous cell carcinoma, or benign.")

uploaded_file = st.file_uploader("Select an image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    processed_image = process_image(image)
    prediction = cnn.predict(processed_image)
    if prediction == 0:
        pred_class = "Benign"
    elif prediction == 1:
        pred_class = "Adenocarcinoma"
    else:
        pred_class = "Squamous Cell Carcinoma"

    st.image(image, caption="Uploaded Image")
    st.header("Cancer Prediction")
    st.write(pred_class)

# /Users/lucialiu/PycharmProjects/LungCancerAIDetection