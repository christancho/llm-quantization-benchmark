from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
import time
from utils import humanize_bytes, humanize_seconds

# Detect available device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}\n")

model_name = "meta-llama/Meta-Llama-3.1-8B-Instruct"
prompt = "Quito is ..."
max_new_tokens = 150

# Tokenizer (shared)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Store results for comparison
results = {}

# ==================== ORIGINAL MODEL ====================
print("=" * 70)
print("ORIGINAL MODEL (Full Precision)")
print("=" * 70)

print("Loading original model...")
original_model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

# Model info
param_dtypes = [param.dtype for param in original_model.parameters()]
original_memory = original_model.get_memory_footprint()
print(f"Parameter dtypes: {set(param_dtypes)}")
print(f"Memory footprint: {humanize_bytes(original_memory)}")

# Inference
print(f"\nGenerating response for: '{prompt}'")
input_tokens = tokenizer(prompt, return_tensors="pt").to(device)

start_time = time.time()
response = original_model.generate(**input_tokens, max_new_tokens=max_new_tokens)
original_time = time.time() - start_time

original_text = tokenizer.batch_decode(response, skip_special_tokens=True)[0]
print(f"Response: {original_text}")
print(f"Time taken: {humanize_seconds(original_time)} ({original_time:.2f}s)")

results["original"] = {
    "memory": original_memory,
    "time": original_time,
    "dtypes": set(param_dtypes)
}

# Clean up
del original_model
torch.cuda.empty_cache()

# ==================== QUANTIZED MODEL ====================
print("\n" + "=" * 70)
print("QUANTIZED MODEL")
print("=" * 70)

# BitsAndBytes 8-bit quantization only works with CUDA
if device == "cuda":
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    print("Loading model with 8-bit quantization...")
    quantized_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    quant_method = "8-bit"
else:
    print(f"8-bit quantization not supported on {device}. Using FP16...")
    quantized_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    quant_method = "FP16"

# Model info
param_dtypes = [param.dtype for param in quantized_model.parameters()]
quantized_memory = quantized_model.get_memory_footprint()
print(f"Quantization method: {quant_method}")
print(f"Parameter dtypes: {set(param_dtypes)}")
print(f"Memory footprint: {humanize_bytes(quantized_memory)}")

# Inference
print(f"\nGenerating response for: '{prompt}'")
input_tokens = tokenizer(prompt, return_tensors="pt").to(device)

start_time = time.time()
response = quantized_model.generate(**input_tokens, max_new_tokens=max_new_tokens)
quantized_time = time.time() - start_time

quantized_text = tokenizer.batch_decode(response, skip_special_tokens=True)[0]
print(f"Response: {quantized_text}")
print(f"Time taken: {humanize_seconds(quantized_time)} ({quantized_time:.2f}s)")

results["quantized"] = {
    "memory": quantized_memory,
    "time": quantized_time,
    "dtypes": set(param_dtypes),
    "method": quant_method
}

# ==================== COMPARISON ====================
print("\n" + "=" * 70)
print("COMPARISON TABLE")
print("=" * 70)

memory_original = results["original"]["memory"]
memory_quantized = results["quantized"]["memory"]
# Negative value = memory saved (improvement), positive = memory increased (regression)
memory_difference = ((memory_quantized - memory_original) / memory_original) * 100

time_original = results["original"]["time"]
time_quantized = results["quantized"]["time"]
# Positive value = slower (regression), negative = faster (improvement)
time_difference = ((time_quantized - time_original) / time_original) * 100

print(f"\n{'Metric':<25} {'Original':<25} {'Quantized':<25} {'Difference':<15}")
print("-" * 90)
print(f"{'Memory Footprint':<25} {humanize_bytes(memory_original):<25} {humanize_bytes(memory_quantized):<25} {memory_difference:+.1f}%")
print(f"{'Inference Time':<25} {humanize_seconds(time_original):<25} {humanize_seconds(time_quantized):<25} {time_difference:+.1f}%")
print(f"{'Data Types':<25} {str(results['original']['dtypes']):<25} {results['quantized']['method']:<25}")

print("\n" + "=" * 70)