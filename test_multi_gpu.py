from llama_cpp import Llama
import os
import time

# Path to the GGUF file
MODEL_FILE = os.path.abspath("models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q5_K_XL.gguf")

def test_multi_gpu():
    if not os.path.exists(MODEL_FILE):
        print(f"Error: Model file not found at {MODEL_FILE}")
        return

    print("Checking multi-GPU support...")
    try:
        # RTX 3090 (24GB) and RTX 5070 Ti (12GB) -> approx 24:12 ratio = 2:1
        # tensor_split expects a list of floats representing the proportion of the model on each GPU
        # For llama-cpp-python, if you have 2 GPUs, you can pass [0.66, 0.33] or similar.
        
        print("Loading model with tensor_split=[1, 1] to start (equal split)...")
        llm = Llama(
            model_path=MODEL_FILE,
            n_gpu_layers=-1, 
            n_ctx=2048,
            tensor_split=[0.5, 0.5], # Equal split for testing
            verbose=True
        )
        print("Model loaded successfully on multiple GPUs!")
        
        response = llm("Hello, how are you?", max_tokens=20)
        print("Response:", response['choices'][0]['text'])

    except Exception as e:
        print(f"Failed to load on multi-GPU: {e}")
        print("Falling back to single GPU check...")
        try:
            llm = Llama(
                model_path=MODEL_FILE,
                n_gpu_layers=-1,
                n_ctx=2048,
                verbose=False
            )
            print("Single GPU load successful.")
        except Exception as e2:
            print(f"Single GPU load failed: {e2}")

if __name__ == "__main__":
    test_multi_gpu()
