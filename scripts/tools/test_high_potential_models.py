import os
import requests

def test_model_connectivity():
    api_key = os.environ["MODELSCOPE_API_KEY"]
    base_url = "https://api-inference.modelscope.cn/v1/chat/completions"
    
    # Select several high-potential models for testing.
    models_to_test = [
        "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "Qwen/Qwen3-235B-A22B-Thinking-2507",
        "deepseek-ai/DeepSeek-V4-Pro",
        "MedAIBase/AntAngelMed",
        "moonshotai/Kimi-K2.5",
        "LLM-Research/c4ai-command-r-plus-08-2024"
    ]
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    print("Testing connectivity for selected high-potential models...")
    
    for model in models_to_test:
        print(f"\nTesting model: {model}...")
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello, short reply please."}],
            "max_tokens": 20
        }
        
        try:
            response = requests.post(base_url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                print(f"SUCCESS: {model} is available.")
                print(f"Response: {response.json()['choices'][0]['message']['content'].strip()}")
            else:
                print(f"FAILED: {model} returned {response.status_code}. Msg: {response.text}")
        except Exception as e:
            print(f"ERROR: {model} failed with exception: {e}")

if __name__ == "__main__":
    test_model_connectivity()
