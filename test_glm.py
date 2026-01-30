import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import time

# Path to the GGUF file
MODEL_FILE = os.path.abspath("models/GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q5_K_XL.gguf")
# Path for tokenizer
TOKENIZER_PATH = os.path.abspath("models/GLM-4.7-Flash")

def test_inference():
    print(f"Attempting to load GGUF: {MODEL_FILE}")
    
    if not os.path.exists(MODEL_FILE):
        print("Error: GGUF file not found.")
        return

    # Memory Settings:
    # Limit CPU RAM strictly to 8GB
    # No limit on VRAM (RTX 3090 has 24GB)
    max_memory = {0: "24GiB", "cpu": "8GiB"}
    
    try:
        start_time = time.time()
        
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
        
        print("Loading GGUF model via Transformers...")
        print(f"Memory constraints: CPU RAM limited to {max_memory['cpu']}")
        
        # We use the GGUF loader in transformers. 
        # If it still complains about deepseek2, we may need to update transformers or use a different loader.
        model = AutoModelForCausalLM.from_pretrained(
            os.path.dirname(MODEL_FILE),
            gguf_file=os.path.basename(MODEL_FILE),
            device_map={"": 0}, # Force all to GPU 0
            max_memory=max_memory,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        
        end_time = time.time()
        print(f"Model loaded in {end_time - start_time:.2f} seconds.")

        # Inference
        prompt = "Hello GLM-4! What are three cool AI projects I should try on my RTX 3090?"
        inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to("cuda")

        print("\n--- Generating ---")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=512)
        
        response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
        print(f"\nResponse:\n{response}")

    except Exception as e:
        print(f"\nError encountered: {e}")
        if "deepseek2" in str(e).lower():
            print("\nNOTE: The GGUF identifies as 'deepseek2' architecture.")
            print("I will try one more adjustment to the code to see if we can trick the loader.")

if __name__ == "__main__":
    test_inference()
