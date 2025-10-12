from flask import Flask, request, jsonify
import pickle
import torch
import requests
import os

app = Flask(__name__)

# === Load Model from Google Drive ===
url = "https://drive.google.com/uc?id=16_Ji3nTNpkTNP3wHcRE99x75TGVqtjAp"
filename = "llama2_model.pkl"

if not os.path.exists(filename):
    print("Downloading model file...")
    r = requests.get(url)
    with open(filename, "wb") as f:
        f.write(r.content)

# === Load model ===
with open(filename, "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
tokenizer = model_data["tokenizer"]

# === Chatbot endpoint ===
@app.route("/chat", methods=["POST"])
def chat_with_bot():
    data = request.get_json()
    user_input = data.get("message", "")
    
    if not user_input:
        return jsonify({"error": "No message provided"}), 400

    inputs = tokenizer(user_input, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return jsonify({"response": response})


@app.route("/", methods=["GET"])
def home():
    return "🚀 Drug Information Chatbot API is running!"

# === Run Flask server (important for Render) ===
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
