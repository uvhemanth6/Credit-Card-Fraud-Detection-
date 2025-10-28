from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open('models/decisiontree.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        feature_order = ["V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
                         "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
                         "V21","V22","V23","V24","V25","V26","V27","V28","Amount"]

        features = [float(data[f]) for f in feature_order]
        values = np.array(features).reshape(1, -1)

        # scale only Amount (last column)
        values[:, -1] = scaler.transform(values[:, -1].reshape(-1, 1)).flatten()

        prediction = model.predict(values)[0]
        return jsonify({'prediction': int(prediction)})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
