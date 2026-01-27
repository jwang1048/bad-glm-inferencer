import torch
import time
import os

# Suppress some warnings if possible, but the PyTorch CUDA capability warning is hard to skip
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

def test_single_gpu(device_id):
    print(f"\nTargeting Device ID: {device_id}")
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return
    
    if device_id >= torch.cuda.device_count():
        print(f"Device {device_id} not found.")
        return

    try:
        device = torch.device(f"cuda:{device_id}")
        name = torch.cuda.get_device_name(device_id)
        print(f"Checking device: {name}")
        
        # Simple math test
        print("Performing matrix multiplication...")
        x = torch.ones((1000, 1000), device=device)
        y = torch.ones((1000, 1000), device=device)
        
        start = time.time()
        z = torch.matmul(x, y)
        # Force completion
        res = z.cpu().sum().item()
        end = time.time()
        
        print(f"Result sum: {res}")
        print(f"Time taken: {end-start:.4f}s")
        print(f"DEVICE {device_id} ({name}) IS WORKING!")
        
    except Exception as e:
        print(f"Error on device {device_id}: {e}")

if __name__ == "__main__":
    print("Testing RTX 3090...")
    test_single_gpu(0)
    print("\nTesting RTX 5070 Ti...")
    test_single_gpu(1)
