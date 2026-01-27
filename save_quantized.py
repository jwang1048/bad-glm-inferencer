import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os

# Paths - Using absolute paths to avoid confusion
BASE_MODEL = os.path.abspath("models/GLM-4.7-Flash")
SAVE_DEST = os.path.abspath("models/GLM-4.7-Flash-4bit")
OFFLOAD_DIR = os.path.abspath("temp_offload")

if not os.path.exists(OFFLOAD_DIR):
    os.makedirs(OFFLOAD_DIR)

def quantize_and_save():
    print(f"Starting quantization of {BASE_MODEL}...")
    print("This will take a few minutes and require ~18GB of additional disk space.")

    # 4-bit configuration (NF4)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    # Load Tokenizer separately
    print("Saving tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.save_pretrained(SAVE_DEST)

    # Load Model with memory-saving flags
    # We restrict CPU RAM usage to 16GB to avoid system OOM
    max_memory = {0: "22GiB", "cpu": "16GiB"}
    
    print("Loading and quantizing model (this uses heavy VRAM)...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto", 
        max_memory=max_memory,
        offload_folder=OFFLOAD_DIR,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16
    )

    print(f"\nModel loaded in 4-bit. Saving weights to {SAVE_DEST}...")
    model.save_pretrained(SAVE_DEST, safe_serialization=True)
    print("\nSUCCESS!")
    print(f"Quantized model is now located at: {SAVE_DEST}")
    print("You can verify it by pointing your inference scripts to this new folder.")

if __name__ == "__main__":
    quantize_and_save()
