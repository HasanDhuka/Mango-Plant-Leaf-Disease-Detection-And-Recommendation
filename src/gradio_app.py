import gradio as gr
import tensorflow as tf
from PIL import Image
import numpy as np

# Load the trained model
model = tf.keras.models.load_model('models/best_model.keras')

# Define the class names
class_names = ['Anthracnose', 'Bacterial Canker', 'Cutting Weevil', 'Die Back', 'Gall Midge', 'Healthy', 'Powdery Mildew', 'Sooty Mould']

def preprocess_image(image):
    """Preprocess the image for model prediction"""
    img = image.resize((224, 224))
    img_array = np.array(img)
    if img_array.shape[-1] == 4:
        img_array = img_array[..., :3]
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(image):
    """Get prediction for the uploaded image"""
    preprocessed_img = preprocess_image(image)
    predictions = model.predict(preprocessed_img)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = float(np.max(predictions[0]))
    return {
        "disease": predicted_class,
        "confidence": confidence
    }

# Create the Gradio interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Mango Leaf Image"),
    outputs=gr.Label(num_top_classes=1, label="Prediction"),
    title="Mango Leaf Disease Detection",
    description="Upload a mango leaf image to detect the disease.",
    examples=[
        ["dataset/test/Anthracnose/20211009_112720.jpg"],
        ["dataset/test/Sooty_Mould/20211009_115354.jpg"]
    ]
)

if __name__ == "__main__":
    iface.launch()
