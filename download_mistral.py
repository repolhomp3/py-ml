from huggingface_hub import hf_hub_download

def download_model():
    print("🔄 Downloading Mistral-7B‑Instruct v0.1 (GGUF) Q4_K_M model...")

    model_path = hf_hub_download(
        repo_id="TheBloke/Mistral-7B-Instruct-v0.1-GGUF",
        filename="mistral-7b-instruct-v0.1.Q4_K_M.gguf",
        repo_type="model",
        local_dir="./models"
    )

    print(f"✅ Model downloaded to: {model_path}")

if __name__ == "__main__":
    download_model()