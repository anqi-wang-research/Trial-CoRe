import os
from trialcore.utils.openai_compatible_client import chat_completion_text

def test_modelscope_connection():
    # Read credentials from environment variables.
    ms_token = os.environ["MODELSCOPE_API_KEY"]
    ds_token = os.getenv("DASHSCOPE_API_KEY")
    
    if ds_token:
        print("DashScope API Key detected. Testing DashScope first...")
        os.environ["DASHSCOPE_API_KEY"] = ds_token
        # DashScope model identifiers commonly include qwen-plus, qwen-max,
        # qwen2.5-72b-instruct, and Qwen3 instruction variants.
        ds_models = ["qwen-max", "qwen-plus", "qwen2.5-72b-instruct"]
        for m in ds_models:
            print(f"\nTesting DashScope with model: {m}...")
            try:
                response = chat_completion_text(model_name=m, messages=[{"role": "user", "content": "hi"}], max_tokens=10)
                if response:
                    print(f"SUCCESS: DashScope model '{m}' is reachable.")
                    return m
            except Exception as e:
                print(f"DashScope FAILED for '{m}': {e}")

    print(f"\nTesting ModelScope with Token: {ms_token[:5]}***...")
    os.environ["MODELSCOPE_API_KEY"] = ms_token
    
    # Try several possible model-ID formats.
    candidate_models = [
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "Qwen/Qwen3-235B-A22B-Instruct",
        "Qwen/Qwen3-235B-A22B",
        "Qwen/Qwen3-72B-Instruct",
        "Qwen/Qwen3-32B-Instruct",
        "Qwen/Qwen3-32B",
    ]
    
    messages = [{"role": "user", "content": "Hello, please reply with 'Connection Successful' if you can hear me."}]
    
    for test_model in candidate_models:
        print(f"\nTesting connection with model: {test_model}...")
        try:
            response = chat_completion_text(
                model_name=test_model,
                messages=messages,
                max_tokens=20
            )
            print(f"Response: {response}")
            if response:
                print(f"SUCCESS: Model '{test_model}' is reachable.")
                return test_model
        except Exception as e:
            print(f"FAILED for '{test_model}': {e}")
    
    return None

if __name__ == "__main__":
    test_modelscope_connection()
