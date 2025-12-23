
import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_PATH = 'model_cnn_bike_car.keras'
CLASS_NAMES = ['Bike', 'Car']
IMAGE_SIZE = 224

# --- LOAD MODEL ---
print(f"Loading model from {MODEL_PATH}...")
try:
    # We need to ensure the model is loaded correctly. 
    # Sometimes custom objects might be needed, but for standard CNN it should be fine.
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Trying to load legacy h5 format if available...")
    try:
        model = load_model('model_cnn_bike_car.h5')
        print("Legacy model loaded successfully!")
    except Exception as e2:
        print(f"CRITICAL ERROR: Could not load model. {e2}")
        model = None

# --- ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    try:
        # Process image
        image = Image.open(file)
        
        # Ensure RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        # Resize
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        
        # Convert to array and normalize
        img_array = img_to_array(image)
        img_array = img_array / 255.0  # Normalize to [0, 1]
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension (1, 224, 224, 3)
        
        # Predict
        prediction = model.predict(img_array)
        class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][class_idx])
        
        result = {
            'class': CLASS_NAMES[class_idx],
            'confidence': confidence,
            'probabilities': {
                CLASS_NAMES[0]: float(prediction[0][0]),
                CLASS_NAMES[1]: float(prediction[0][1])
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
