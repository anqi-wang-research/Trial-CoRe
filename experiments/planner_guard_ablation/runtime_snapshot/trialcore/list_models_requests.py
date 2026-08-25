import os
import requests

def list_modelscope_models():
    api_key = os.environ["MODELSCOPE_API_KEY"]
    base_url = "https://api-inference.modelscope.cn/v1"
    
    print(f"Fetching models from ModelScope API...")
    url = f"{base_url.rstrip('/')}/models"
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        models = []
        for item in data.get("data", []):
            models.append(item.get("id"))
            
        print(f"Total models found: {len(models)}")
        
        # Categorize models
        categories = {
            "Qwen": [],
            "DeepSeek": [],
            "GLM": [],
            "Yi": [],
            "Other": []
        }
        
        for m in sorted(models):
            found = False
            for cat in categories:
                if cat.lower() in m.lower():
                    categories[cat].append(m)
                    found = True
                    break
            if not found:
                categories["Other"].append(m)
                
        for cat, m_list in categories.items():
            if m_list:
                print(f"\n--- {cat} Models ({len(m_list)}) ---")
                # Show top 20 or so if too many
                for m in m_list[:30]:
                    print(f"  - {m}")
                if len(m_list) > 30:
                    print(f"  ... and {len(m_list)-30} more")
                    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    list_modelscope_models()
