from modelscope import snapshot_download
import os

model_id = 'Qwen/Qwen3-30B-A3B-Instruct-2507'
save_dir = os.environ.get("TRIALCORE_QWEN30B_DIR", "models/Qwen3-30B-A3B-Instruct-2507")

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

print(f"Starting download for {model_id}...")
model_dir = snapshot_download(model_id, cache_dir=save_dir)
print(f"Model downloaded to: {model_dir}")
