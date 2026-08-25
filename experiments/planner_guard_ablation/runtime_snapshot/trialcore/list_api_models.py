import os
from trialcore.utils.openai_compatible_client import list_models_best_effort

def list_available_models():
    # Mock the environment variable.
    _ = os.environ["MODELSCOPE_API_KEY"]
    
    print("Fetching available models from ModelScope API...")
    try:
        models = list_models_best_effort()
        if models:
            print(f"Available models ({len(models)}):")
            for m in sorted(models):
                print(f" - {m}")
            
            # Check for Qwen3-related models.
            qwen3_models = [m for m in models if "qwen3" in m.lower()]
            if qwen3_models:
                print(f"\nFound {len(qwen3_models)} Qwen3 related models:")
                for m in sorted(qwen3_models):
                    print(f" - {m}")
            else:
                print("\nNo Qwen3 related models found in the list.")
        else:
            print("No models returned from API.")
    except Exception as e:
        print(f"Error fetching models: {e}")

if __name__ == "__main__":
    list_available_models()
