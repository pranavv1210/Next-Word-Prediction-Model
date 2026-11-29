from flask import Flask, request, jsonify
from flask_cors import CORS, cross_origin
from transformers import pipeline

app = Flask(__name__)
CORS(app)

print("Loading pre-trained GPT-2 model...")
try:
    pipe = pipeline("text-generation", model="gpt2")
    print("Model loaded successfully!")
except Exception:
    pipe = None
    app.logger.exception("Model loading failed")


@app.route('/predict', methods=['POST'])
@cross_origin()
def predict():
    """API endpoint for prediction."""
    if pipe is None:
        return jsonify({'error': 'Model failed to load'}), 500

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'Expected a JSON object'}), 400

    seed_text = data.get('text')
    if not isinstance(seed_text, str):
        return jsonify({'error': 'Text must be a string'}), 400

    seed_text = seed_text.strip()
    if not seed_text:
        return jsonify({'error': 'Text cannot be empty'}), 400
    if len(seed_text) > 500:
        return jsonify({'error': 'Text must be 500 characters or fewer'}), 400

    try:
        predictions = pipe(
            seed_text,
            max_new_tokens=1,
            do_sample=True,
            top_k=50,
            return_full_text=False,
        )
        predicted_text = predictions[0]['generated_text']
        return jsonify({'prediction': predicted_text.strip()})
    except Exception:
        app.logger.exception("Next-word prediction failed")
        return jsonify({'error': 'Prediction could not be completed.'}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
