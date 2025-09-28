from transformers import pipeline
import time

models = [
    "gpt2",
    "distilgpt2",
    "facebook/opt-1.3b",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
]

prompt = "In the future, artificial intelligence will"

for model in models:
    print(f"\n🔧 Benchmarking {model}")
    try:
        start = time.time()
        pipe = pipeline("text-generation", model=model, device="mps")
        gen = pipe(prompt, max_new_tokens=50)
        end = time.time()
        print(f"✅ Output: {gen[0]['generated_text']}")
        print(f"⏱️ Inference Time: {end - start:.2f} seconds")
    except Exception as e:
        print(f"❌ Failed to run {model}: {e}")