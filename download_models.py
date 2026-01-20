from huggingface_hub import hf_hub_download, snapshot_download
import os

# Define operations: (function, args, local_dir)
downloads = [
    {
        "name": "Llama 3.1 8B Instruct",
        "func": snapshot_download,
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "local_dir": os.path.abspath("models/Llama-3.1-8B-Instruct"),
        "kwargs": {"local_dir_use_symlinks": True}
    },
    {
        "name": "GLM 4.7 Flash GGUF",
        "func": hf_hub_download,
        "repo_id": "unsloth/GLM-4.7-Flash-GGUF",
        "filename": "GLM-4.7-Flash-UD-Q5_K_XL.gguf",
        "local_dir": os.path.abspath("models/GLM-4.7-Flash-GGUF"),
        "kwargs": {"local_dir_use_symlinks": False}
    }
]

for item in downloads:
    print(f"\n--- Downloading {item['name']} ---")
    dest = item['local_dir']
    print(f"Saving to: {dest}")
    
    if not os.path.exists(dest):
        os.makedirs(dest)
        
    try:
        # Prepare arguments
        kwargs = item.get("kwargs", {})
        kwargs['repo_id'] = item['repo_id']
        kwargs['local_dir'] = dest
        
        if 'filename' in item:
            kwargs['filename'] = item['filename']
            
        file_path = item['func'](**kwargs)
        print(f"Successfully finished {item['name']}")
    except Exception as e:
        print(f"Error downloading {item['name']}: {e}")
