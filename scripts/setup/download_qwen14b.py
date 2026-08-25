from modelscope import snapshot_download
import os

model_id = 'qwen/Qwen2.5-14B-Instruct'
save_dir = os.environ.get("TRIALCORE_QWEN14B_DIR", "models/Qwen2.5-14B-Instruct")

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

print(f"Starting download for {model_id}...")
model_dir = snapshot_download(model_id, cache_dir=save_dir)
print(f"Model downloaded to: {model_dir}")
