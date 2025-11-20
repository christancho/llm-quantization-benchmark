from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
import time
import os
from utils import humanize_bytes, humanize_seconds, calculate_throughput, calculate_semantic_similarity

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

# Reset memory tracking
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

start_time = time.time()
response = original_model.generate(**input_tokens, max_new_tokens=max_new_tokens)
original_time = time.time() - start_time

# Get peak memory
if device == "cuda":
    original_peak_memory = torch.cuda.max_memory_allocated()
else:
    original_peak_memory = 0  # Not easily available on MPS/CPU

original_text = tokenizer.batch_decode(response, skip_special_tokens=True)[0]
original_num_tokens = response.shape[1] - input_tokens["input_ids"].shape[1]
original_throughput = calculate_throughput(original_num_tokens, original_time)

print(f"Response: {original_text}")
print(f"Time taken: {humanize_seconds(original_time)} ({original_time:.2f}s)")
print(f"Throughput: {original_throughput:.2f} tokens/s")
if original_peak_memory > 0:
    print(f"Peak memory: {humanize_bytes(original_peak_memory)}")

results["original"] = {
    "memory": original_memory,
    "peak_memory": original_peak_memory,
    "time": original_time,
    "throughput": original_throughput,
    "num_tokens": original_num_tokens,
    "text": original_text,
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

# Reset memory tracking
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

start_time = time.time()
response = quantized_model.generate(**input_tokens, max_new_tokens=max_new_tokens)
quantized_time = time.time() - start_time

# Get peak memory
if device == "cuda":
    quantized_peak_memory = torch.cuda.max_memory_allocated()
else:
    quantized_peak_memory = 0  # Not easily available on MPS/CPU

quantized_text = tokenizer.batch_decode(response, skip_special_tokens=True)[0]
quantized_num_tokens = response.shape[1] - input_tokens["input_ids"].shape[1]
quantized_throughput = calculate_throughput(quantized_num_tokens, quantized_time)

print(f"Response: {quantized_text}")
print(f"Time taken: {humanize_seconds(quantized_time)} ({quantized_time:.2f}s)")
print(f"Throughput: {quantized_throughput:.2f} tokens/s")
if quantized_peak_memory > 0:
    print(f"Peak memory: {humanize_bytes(quantized_peak_memory)}")

results["quantized"] = {
    "memory": quantized_memory,
    "peak_memory": quantized_peak_memory,
    "time": quantized_time,
    "throughput": quantized_throughput,
    "num_tokens": quantized_num_tokens,
    "text": quantized_text,
    "dtypes": set(param_dtypes),
    "method": quant_method
}

# ==================== COMPARISON ====================
print("\n" + "=" * 70)
print("COMPARISON TABLE")
print("=" * 70)

# Calculate metrics
memory_original = results["original"]["memory"]
memory_quantized = results["quantized"]["memory"]
memory_difference = ((memory_quantized - memory_original) / memory_original) * 100

time_original = results["original"]["time"]
time_quantized = results["quantized"]["time"]
time_difference = ((time_quantized - time_original) / time_original) * 100

throughput_original = results["original"]["throughput"]
throughput_quantized = results["quantized"]["throughput"]
throughput_difference = ((throughput_quantized - throughput_original) / throughput_original) * 100

# Calculate semantic similarity
print("\nCalculating semantic similarity...")
try:
    similarity = calculate_semantic_similarity(
        results["original"]["text"],
        results["quantized"]["text"]
    )
    print(f"Semantic similarity: {similarity:.3f}")
except Exception as e:
    print(f"Could not calculate semantic similarity: {e}")
    similarity = None

# Peak memory (CUDA only)
peak_memory_original = results["original"]["peak_memory"]
peak_memory_quantized = results["quantized"]["peak_memory"]
peak_memory_available = peak_memory_original > 0 and peak_memory_quantized > 0

if peak_memory_available:
    peak_memory_difference = ((peak_memory_quantized - peak_memory_original) / peak_memory_original) * 100

# Display comparison table
print(f"\n{'Metric':<25} {'Original':<25} {'Quantized':<25} {'Difference':<15}")
print("-" * 90)
print(f"{'Model Size (RAM)':<25} {humanize_bytes(memory_original):<25} {humanize_bytes(memory_quantized):<25} {memory_difference:+.1f}%")
print(f"{'Inference Time':<25} {humanize_seconds(time_original):<25} {humanize_seconds(time_quantized):<25} {time_difference:+.1f}%")
print(f"{'Throughput':<25} {throughput_original:.2f} tok/s{'':<17} {throughput_quantized:.2f} tok/s{'':<17} {throughput_difference:+.1f}%")
if peak_memory_available:
    print(f"{'Peak Memory (Inference)':<25} {humanize_bytes(peak_memory_original):<25} {humanize_bytes(peak_memory_quantized):<25} {peak_memory_difference:+.1f}%")
if similarity is not None:
    print(f"{'Output Similarity':<25} N/A{'':<21} {similarity:.3f}{'':<19}")
print(f"{'Data Types':<25} {str(results['original']['dtypes']):<25} {results['quantized']['method']:<25}")

print("\n" + "=" * 70)