import os
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"D:\hf_cache\hub"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"

from huggingface_hub import snapshot_download

MODEL_ID = "allenai/OLMoE-1B-7B-0924"

if __name__ == "__main__":
    print(f"Downloading {MODEL_ID} to D:\\hf_cache ...")
    print("Nothing will be stored on C: drive.\n")
    path = snapshot_download(repo_id=MODEL_ID)
    print(f"\nDone! Model cached at: {path}")
