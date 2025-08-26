import os
import base64
import re
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
from io import BytesIO

app = Flask(__name__)
model = load_model("model/digit_cnn_model.h5")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    image_data = re.sub('^data:image/.+;base64,', '', data['image'])
    image = Image.open(BytesIO(base64.b64decode(image_data))).convert('L')
    image = ImageOps.invert(image)
    image = image.resize((28, 28))
    image = np.array(image).astype('float32') / 255.0
    image = image.reshape(1, 28, 28, 1)
    prediction = model.predict(image)
    predicted_class = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    return jsonify({'prediction': predicted_class, 'confidence': confidence})

if __name__ == "__main__":
    app.run(debug=True)
