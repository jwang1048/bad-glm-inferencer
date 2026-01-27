import torch
import time

def test_gpu_compute(device_id):
    try:
        device = torch.device(f"cuda:{device_id}")
        gpu_name = torch.cuda.get_device_name(device_id)
        print(f"\n--- Testing Compute on {gpu_name} (ID: {device_id}) ---")
        
        # Create two large matrices
        size = 8192
        print(f"Creating two {size}x{size} matrices on {gpu_name}...")
        a = torch.randn(size, size, device=device, dtype=torch.float32)
        b = torch.randn(size, size, device=device, dtype=torch.float32)
        
        # Warm up
        print("Warming up...")
        for _ in range(3):
            torch.matmul(a, b)
        torch.cuda.synchronize(device)
        
        # Benchmark matrix multiplication
        print("Running benchmark (10 iterations)...")
        start_time = time.time()
        for _ in range(10):
            c = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 10
        tflops = (2 * size**3) / (avg_time * 1e12)
        
        print(f"Average time per multiplication: {avg_time:.4f} seconds")
        print(f"Approximate performance: {tflops:.2f} TFLOPS")
        print("Compute test PASSED!")

    except Exception as e:
        print(f"Compute test FAILED on device {device_id}: {e}")

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA is not available.")
    else:
        num_devices = torch.cuda.device_count()
        print(f"Found {num_devices} CUDA devices.")
        
        # Test RTX 3090 (usually 0)
        test_gpu_compute(0)
        
        # Test RTX 5070 Ti (usually 1)
        if num_devices > 1:
            test_gpu_compute(1)
        else:
            print("\nDevice 1 not found for comparison.")
