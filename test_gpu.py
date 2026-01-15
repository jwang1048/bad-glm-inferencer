import torch
import sys

def test_cuda():
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if not cuda_available:
        print("CUDA is not available. Please check your drivers and PyTorch installation.")
        return

    device_count = torch.cuda.device_count()
    print(f"Number of GPUs: {device_count}")

    for i in range(device_count):
        print(f"\n--- GPU {i} ---")
        print(f"Name: {torch.cuda.get_device_name(i)}")
        print(f"Capability: {torch.cuda.get_device_capability(i)}")
        
        # Get memory info
        properties = torch.cuda.get_device_properties(i)
        total_memory = properties.total_memory / (1024**3) # Convert to GB
        print(f"Total Memory: {total_memory:.2f} GB")

    # Simple computation test
    print("\n--- Running computation test ---")
    try:
        # Move a tensor to the first GPU
        device = torch.device("cuda:0")
        x = torch.randn(1000, 1000).to(device)
        y = torch.randn(1000, 1000).to(device)
        
        # Perform matrix multiplication
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        z = torch.matmul(x, y)
        end_event.record()
        
        # Wait for operation to complete
        torch.cuda.synchronize()
        
        print(f"Matrix multiplication (1000x1000) successful on {torch.cuda.get_device_name(0)}")
        print(f"Computation time: {start_event.elapsed_time(end_event):.2f} ms")
        
        # Check if the result is correct (just a sanity check)
        print(f"Result shape: {z.shape}")
        
    except Exception as e:
        print(f"An error occurred during computation: {e}")

if __name__ == "__main__":
    test_cuda()
