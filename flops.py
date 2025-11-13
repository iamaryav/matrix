import torch
import time

# Check AMD/ROCm FIRST
if torch.version.hip is not None:
    device = torch.device("cuda:0")
    device_type = "AMD"
    device_name = torch.cuda.get_device_name(0)
elif torch.cuda.is_available():
    device = torch.device("cuda:0")
    device_type = "Nvidia"
    device_name = torch.cuda.get_device_name(0)
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    device_type = "Apple"
    device_name = "Apple Silicon"
else:
    device = torch.device("cpu")
    device_type = "CPU"
    device_name = "CPU"
    print(f"No GPU detected, Using CPU")

print("-"*60)
print(f"Device: {device_type}, device_type: {device_name}")
print("-"*60)

# play with these sizes to find out the best for your CPU and GPU
# keep in mind that your size should be divisible by 2
sizes = [512, 1024, 2048, 3072, 4096] if device.type == "cpu" else [512, 1024, 2048, 3072, 4096, 5120, 6144, 7188, 8192]
results = []

for size in sizes:
    print(f"Testing {size}x{size} matrices...")

    # create matrices using torch random
    A = torch.randn(size, size, device=device, dtype=torch.float32)
    B = torch.randn(size, size, device=device, dtype=torch.float32)

    # warmup
    for _ in range(5):
        C = torch.matmul(A, B)
    
    # snychronize
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    
    # benchmark
    iterations = 20 if device.type == "cpu" else 50
    start_time = time.time()
    for _ in range(iterations):
        C = torch.matmul(A, B)
    
    # snychronize
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    elapsed_time = time.time() - start_time

    # FLOPS Calculation
    # For each element in C we do
    # N MUL + N Sum = 2N
    # we have N**2 element so
    # total 2 * (N**3) Operations

    flops_per_matmul = 2 * size**3
    total_flops = flops_per_matmul * iterations
    tflops = (total_flops / elapsed_time) / 1e12
    results.append((size, tflops))

    # memory and cache cleanup for next size
    del A, B, C
    if device.type == "cuda":
        torch.cuda.empty_cache()
    
print("\n" + "-"*60)
best_size, best_tflops = max(results, key=lambda x:x[1])
for size, tflops in results:
    marker = " <--- BEST" if size == best_size else ""
    print(f"size {size:5d}: {tflops:6.2f} TFLOPS{marker}")

print(f"\nOptimal matrix size: {best_size}x{best_size}")
print(f"Maximum TFLOPS: {best_tflops:.2f}")
print("" + "-"*60)