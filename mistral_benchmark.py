from llama_cpp import Llama
import time
import statistics

model_path = "./models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"
prompt = "What is the capital of France?"
runs = 5  # Number of runs for averaging
max_tokens = 50

llm = Llama(model_path=model_path, n_ctx=512, n_threads=6)

# Warm-up run (not timed)
_ = llm(prompt, max_tokens=max_tokens)

durations = []

for i in range(runs):
    start = time.time()
    output = llm(prompt, max_tokens=max_tokens)
    duration = time.time() - start
    durations.append(duration)
    print(f"Run {i+1}: {output['choices'][0]['text'].strip()} ({duration:.2f}s)")

# Benchmark summary
avg_time = statistics.mean(durations)
std_dev = statistics.stdev(durations)
tokens_per_sec = max_tokens / avg_time

print(f"\nBenchmark Summary:")
print(f"Average Inference Time: {avg_time:.2f}s ± {std_dev:.2f}s")
print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")