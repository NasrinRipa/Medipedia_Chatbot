import gradio as gr
import pickle
import torch
import requests
import os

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

# === Define chatbot function ===
def chat_with_bot(user_input):
    inputs = tokenizer(user_input, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# === Gradio Interface ===
demo = gr.Interface(
    fn=chat_with_bot,
    inputs=gr.Textbox(lines=2, placeholder="Ask me something..."),
    outputs="text",
    title="Drug Information Chatbot"
)

# === Important for Render ===
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
