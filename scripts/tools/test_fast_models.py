import os
import requests
import time

def test_fast_high_quality_models():
    api_key = os.environ["MODELSCOPE_API_KEY"]
    base_url = "https://api-inference.modelscope.cn/v1/chat/completions"
    
    # Select fast, capable, widely recognized small-to-medium models.
    fast_models = [
        "deepseek-ai/DeepSeek-V3",
        "Qwen/Qwen2.5-72B-Instruct",
        "LLM-Research/Meta-Llama-3.1-70B-Instruct",
        "mistralai/Mistral-Small-Instruct-2409",
        "01ai/Yi-1.5-34B-Chat",
    ]
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    print("Testing connectivity and speed for fast, high-quality models...")
    
    for model in fast_models:
        print(f"\nTesting model: {model}...")
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Explain clinical trial matching in one sentence."}],
            "max_tokens": 50
        }
        
        start_time = time.time()
        try:
            response = requests.post(base_url, headers=headers, json=payload, timeout=30)
            elapsed = time.time() - start_time
            if response.status_code == 200:
                content = response.json()['choices'][0]['message']['content'].strip()
                print(f"SUCCESS: {model}")
                print(f"Time Taken: {elapsed:.2f}s")
                print(f"Response: {content[:100]}...")
            else:
                print(f"FAILED: {model} (Status: {response.status_code})")
        except Exception as e:
            print(f"ERROR: {model} failed with exception: {e}")

if __name__ == "__main__":
    test_fast_high_quality_models()
