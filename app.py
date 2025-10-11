# app.py
import os
import torch
import pickle
import requests
import gradio as gr
from transformers import pipeline

# -----------------------------
# 1️⃣ Download model from Google Drive
# -----------------------------
def download_file_from_google_drive(url, dest_path):
    file_id = url.split('/d/')[1].split('/')[0]
    download_url = f'https://drive.google.com/uc?export=download&id={file_id}'
    r = requests.get(download_url, allow_redirects=True)
    with open(dest_path, 'wb') as f:
        f.write(r.content)

# Download the model if not already present
if not os.path.exists("llama2_model.pkl"):
    print("Downloading model from Google Drive...")
    download_file_from_google_drive(
        "https://drive.google.com/file/d/16_Ji3nTNpkTNP3wHcRE99x75TGVqtjAp/view?usp=sharing",
        "llama2_model.pkl"
    )

# -----------------------------
# 2️⃣ Load model and tokenizer
# -----------------------------
print("Loading model from pickle...")
with open("llama2_model.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
tokenizer = model_data["tokenizer"]
print("Model loaded successfully!")

# -----------------------------
# 3️⃣ Create text-generation pipeline
# -----------------------------
generate_text = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    torch_dtype=torch.float16,
    device_map="auto",
    max_new_tokens=512,
    temperature=0.3,
    repetition_penalty=1.1
)

# -----------------------------
# 4️⃣ Define chatbot function
# -----------------------------
def chat_with_bot(message, history):
    history_text = " ".join([f"Human: {m[0]} Assistant: {m[1]}" for m in history])
    input_text = f"{history_text} Human: {message}\nAssistant:"
    output = generate_text(input_text, max_new_tokens=256)[0]["generated_text"]
    answer = output.split("Assistant:")[-1].strip()
    history.append((message, answer))
    return history, history

# -----------------------------
# 5️⃣ Gradio interface
# -----------------------------
demo = gr.ChatInterface(
    fn=chat_with_bot,
    title="💊 Medical Assistant Chatbot (LLaMA-2)",
    description="Ask about drugs, side effects, and dosages.",
)

# -----------------------------
# 6️⃣ Launch the app
# -----------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
