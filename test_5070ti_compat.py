import torch

print("Starting explicit 5070 Ti compatibility test...")
try:
    if torch.cuda.device_count() < 2:
        print("Error: Only one GPU detected. Need device 1 for 5070 Ti.")
    else:
        device = torch.device("cuda:1")
        print(f"Attempting to allocate on: {torch.cuda.get_device_name(1)}")
        
        # This is where the incompatibility usually throws a RuntimeError
        x = torch.randn(10, 10, device=device)
        print("Allocation successful.")
        
        y = x @ x
        print("Matrix multiplication successful.")
        print(f"Result (sum): {y.sum().item()}")
        print("\nSUCCESS: The 5070 Ti is functioning with this PyTorch version.")

except Exception as e:
    print("\n--- TEST FAILED ---")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {e}")
    print("\nLikely Cause: Your current PyTorch version only supports up to CUDA Capability 9.0 (Hopper), but the RTX 5070 Ti is Capability 12.0 (Blackwell).")
    print("You may need to install the nightly/latest version of PyTorch with CUDA 12.8+ support.")
