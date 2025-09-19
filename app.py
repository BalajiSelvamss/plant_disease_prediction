from flask import Flask, render_template, request, redirect
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
import io
from PIL import Image

app = Flask(__name__)

# Load the Keras model
MODEL_PATH = 'crop_disease_model.h5'  # Update with your model's path
model = load_model(MODEL_PATH)

# Set image input dimensions for the model
IMG_HEIGHT, IMG_WIDTH = 128, 128  # Update with your model's input size if different

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Class labels as per your dataset structure
    class_labels = [
        'Cercospora Leaf Spot (Gray Leaf Spot)', 
        'Common Rust', 
        'Healthy'
    ]

    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    
    if file:
        # Read the image file and convert it to a PIL image
        image = Image.open(io.BytesIO(file.read()))
        image = image.resize((IMG_HEIGHT, IMG_WIDTH))  # Resize the image
        image = img_to_array(image)
        image = np.expand_dims(image, axis=0)  # Add batch dimension
        image = image / 255.0  # Scale pixel values to [0, 1]

        # Make prediction
        prediction = model.predict(image)
        predicted_class = np.argmax(prediction, axis=1)

        # Check if predicted_class is empty or out of bounds
        if predicted_class.size == 0 or predicted_class[0] >= len(class_labels):
            return render_template('result.html', label="Unknown")

        # Get the predicted label
        predicted_label = class_labels[predicted_class[0]]

        # Return prediction
        return render_template('result.html', label=predicted_label)

    return redirect(request.url)

if __name__ == '__main__':
    app.run(debug=True)
