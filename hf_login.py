from huggingface_hub import login
import os

try:
    with open('hugging_face_token', 'r') as f:
        token = f.read().strip().replace('.', '')
    
    print(f"Attempting login with token starting with: {token[:6]}...")
    login(token=token)
    print("\nSuccessfully logged in to Hugging Face!")
except Exception as e:
    print(f"An error occurred: {e}")
