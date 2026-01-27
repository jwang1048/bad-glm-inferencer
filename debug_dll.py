import os
import ctypes
import sys
import glob

print(f"Python Executable: {sys.executable}")
print(f"CWD: {os.getcwd()}")

# Check Environment Variables
print("\n--- Environment Variables ---")
cuda_path = os.environ.get("CUDA_PATH")
print(f"CUDA_PATH: {cuda_path}")

path_dirs = os.environ.get("PATH", "").split(";")
print(f"PATH has {len(path_dirs)} entries.")

# helper to check file existence
def check_dll(name, search_paths):
    found = []
    for p in search_paths:
        if not os.path.isdir(p): continue
        fpath = os.path.join(p, name)
        if os.path.exists(fpath):
            found.append(fpath)
    return found

print("\n--- Checking for CUDA DLLs ---")
# Look for standard CUDA 13 DLLs
targets = ["cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll", "zlibwapi.dll"]

search_locations = path_dirs + [os.path.join(cuda_path, "bin")] if cuda_path else path_dirs

for t in targets:
    found = check_dll(t, search_locations)
    if found:
        print(f"FOUND {t} at:")
        for f in found:
            print(f"  - {f}")
    else:
        print(f"MISSING {t} - Not found in PATH or CUDA_PATH/bin")

print("\n--- Attempting ctypes Load ---")
# Try to load dependent DLLs explicitly to see what happens
try:
    if cuda_path:
        dll_path = os.path.join(cuda_path, "bin", "cudart64_13.dll")
        if os.path.exists(dll_path):
            print(f"loading {dll_path}...")
            ctypes.CDLL(dll_path)
            print("Success.")
        else:
            print(f"path {dll_path} does not exist.")
except Exception as e:
    print(f"Failed to load cudart64_13.dll: {e}")

# print("\n--- Checking llama-cpp-python internals ---")
# Skipping direct import to avoid crash loop if it loads on import

