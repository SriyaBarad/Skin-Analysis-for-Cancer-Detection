from flask import Flask, render_template, request, redirect, url_for
import os
from keras.models import load_model
from keras.utils import load_img, img_to_array  # Ensure these imports are included
import numpy as np
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load your model with the correct custom object
model = load_model('model/skin_cancer_model.h5')
def model_predict(img_path, model):
    # Load the image with the correct method
    img = load_img(img_path, target_size=(224, 224))  # Make sure this matches your model's input size
    img_array = img_to_array(img)  # Convert the image to a numpy array
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize the image
    prediction = model.predict(img_array)  # Make the prediction
    return prediction

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_image():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            prediction = model_predict(file_path, model)
            class_label = 'Malignant' if prediction[0][0] > 0.5 else 'Benign'
            return render_template('index.html', prediction=class_label, img_path=file_path)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}

if __name__ == "__main__":
    app.run(debug=True)
