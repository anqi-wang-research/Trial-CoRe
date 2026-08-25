import os


def _clean_endpoint(endpoint: str) -> str:
    return (endpoint or "").strip().rstrip("/")


def get_llm_provider() -> str:
    """
    Return a lightweight provider label for logging / conditional behavior.

    Supported values:
    - "vllm"
    - "groq"
    - "modelscope"
    - "openai_compatible"
    - "ollama"
    """
    explicit = _clean_endpoint(os.getenv("TRIALCORE_LLM_PROVIDER"))
    if explicit:
        return explicit.lower()

    if _clean_endpoint(os.getenv("VLLM_API_BASE")) or _clean_endpoint(os.getenv("VLLM_API_KEY")):
        return "vllm"

    if _clean_endpoint(os.getenv("GROQ_API_KEY")):
        return "groq"

    if _clean_endpoint(os.getenv("DASHSCOPE_API_KEY")):
        return "dashscope"

    if _clean_endpoint(os.getenv("MODELSCOPE_API_BASE_URL")) or _clean_endpoint(os.getenv("MODELSCOPE_API_KEY")) or _clean_endpoint(os.getenv("MODELSCOPE_SDK_TOKEN")):
        return "modelscope"

    if _clean_endpoint(os.getenv("TRIALCORE_API_BASE_URL")) or _clean_endpoint(os.getenv("TRIALCORE_API_KEY")):
        return "openai_compatible"

    if _clean_endpoint(os.getenv("OPENAI_ENDPOINT")):
        return "openai_compatible"

    return "ollama"


def get_ollama_host() -> str:
    """
    Backward-compatible Ollama host resolver.
    """
    endpoint = (
        _clean_endpoint(os.getenv("OLLAMA_HOST"))
        or _clean_endpoint(os.getenv("OPENAI_ENDPOINT"))
        or "http://localhost:11434"
    )
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    return endpoint.rstrip("/")


def get_openai_base_url() -> str:
    """
    Resolve an OpenAI-compatible base URL for all chat-completion calls.

    Priority:
    1. TRIALCORE_API_BASE_URL
    2. VLLM_API_BASE
    3. MODELSCOPE_API_BASE_URL
    4. OPENAI_ENDPOINT
    5. OLLAMA_HOST + /v1
    6. http://localhost:11434/v1
    """
    endpoint = (
        _clean_endpoint(os.getenv("TRIALCORE_API_BASE_URL"))
        or _clean_endpoint(os.getenv("VLLM_API_BASE"))
        or _clean_endpoint(os.getenv("MODELSCOPE_API_BASE_URL"))
        or _clean_endpoint(os.getenv("OPENAI_ENDPOINT"))
    )
    if endpoint:
        return endpoint

    if _clean_endpoint(os.getenv("DASHSCOPE_API_KEY")):
        return "https://dashscope.aliyuncs.com/compatible-mode/v1"

    if _clean_endpoint(os.getenv("MODELSCOPE_API_KEY")) or _clean_endpoint(os.getenv("MODELSCOPE_SDK_TOKEN")):
        return "https://api-inference.modelscope.cn/v1"

    ollama_host = _clean_endpoint(os.getenv("OLLAMA_HOST"))
    if not ollama_host:
        return "http://localhost:11434/v1"

    if ollama_host.endswith("/v1"):
        return ollama_host
    return f"{ollama_host}/v1"


def get_openai_api_key() -> str:
    """
    Resolve the API key for OpenAI-compatible providers, including ModelScope.

    Priority:
    1. TRIALCORE_API_KEY
    2. VLLM_API_KEY
    3. GROQ_API_KEY
    4. MODELSCOPE_API_KEY
    5. MODELSCOPE_SDK_TOKEN
    6. OPENAI_API_KEY
    7. "ollama" for local Ollama-compatible endpoints
    """
    api_key = (
        os.getenv("TRIALCORE_API_KEY")
        or os.getenv("VLLM_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("MODELSCOPE_API_KEY")
        or os.getenv("MODELSCOPE_SDK_TOKEN")
        or os.getenv("OPENAI_API_KEY")
    )
    if api_key:
        return api_key.strip()

    base_url = get_openai_base_url().lower()
    if "localhost:11434" in base_url or "127.0.0.1:11434" in base_url or "ollama" in base_url:
        return "ollama"
    return ""


def require_openai_compatible_config() -> tuple[str, str]:
    base_url = get_openai_base_url()
    api_key = get_openai_api_key()
    if not base_url:
        raise ValueError(
            "No LLM API base URL configured. Set TRIALCORE_API_BASE_URL, VLLM_API_BASE, MODELSCOPE_API_BASE_URL, OPENAI_ENDPOINT, or OLLAMA_HOST."
        )
    if not api_key:
        raise ValueError(
            "No LLM API key configured. Set TRIALCORE_API_KEY, VLLM_API_KEY, GROQ_API_KEY, MODELSCOPE_API_KEY, MODELSCOPE_SDK_TOKEN, or OPENAI_API_KEY."
        )
    return base_url, api_key
