from llama_cpp import Llama
import time

def main():
    model_path = "./models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"
    prompt = "What is the capital of France?"

    print("🧠 Loading model...")
    llm = Llama(model_path=model_path, n_ctx=512, n_threads=6)

    print("⚡ Running inference...")
    start_time = time.time()
    output = llm(prompt, max_tokens=50)
    end_time = time.time()

    result = output["choices"][0]["text"].strip()
    print("\n📣 Result:")
    print(result)
    print(f"\n⏱️ Inference time: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    main()