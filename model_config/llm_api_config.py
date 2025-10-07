import os
from dotenv import load_dotenv

# 加载.env文件中的环境变量
load_dotenv()

# name = model_config.get("name", model_name),
# api_type = api_type,
# api_key = model_config["token"],
# base_url = model_config.get("api_url"),
# model_id = model_config.get("model_id"),
# max_tokens = model_config.get("max_tokens"),
# timeout = model_config.get("timeout", 30)

# 模型配置
CONFIG = {
    "MODELS": {
        "gpt-4.1-mini-yunwu": {
            "name": "gpt-4.1-mini-yunwu",
            "api_url": os.getenv("GPT_4.1_MINI_2025_04_14_URL_YUNWU"),
            "token": os.getenv("GPT_4.1_MINI_2025_04_14_TOKEN_YUNWU"),
            "model_id": os.getenv("GPT_4.1_MINI_2025_04_14_ID_YUNWU"),
            "calling_style": "openai",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "gemini-2.5-flash-preview-05-20-yunwu": {
            "name": "gemini-2.5-flash-preview-05-20-yunwu",
            "api_url": os.getenv("GEMINI_2.5_FLASH_PREVIEW_05_20_URL_YUNWU"),
            "token": os.getenv("GEMINI_2.5_FLASH_PREVIEW_05_20_TOKEN_YUNWU"),
            "model_id": os.getenv("GEMINI_2.5_FLASH_PREVIEW_05_20_ID_YUNWU"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "qwen3-4b": {
            "name": "qwen3-4b",
            "api_url": os.getenv("QWEN3_4B_URL_OFFICIAL"),
            "token": os.getenv("QWEN3_4B_TOKEN_OFFICIAL"),
            "model_id": os.getenv("QWEN3_4B_ID_OFFICIAL"),
            "calling_style": "openai",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "qwen3-8b": {
            "name": "qwen3-8b",
            "api_url": os.getenv("QWEN3_8B_URL_OFFICIAL"),
            "token": os.getenv("QWEN3_8B_TOKEN_OFFICIAL"),
            "model_id": os.getenv("QWEN3_8B_ID_OFFICIAL"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "glm-4.5-air": {
            "name": "glm-4.5-air",
            "api_url": os.getenv("GLM_4_5_AIR_URL_OFFICIAL"),
            "token": os.getenv("GLM_4_5_AIR_TOKEN_OFFICIAL"),
            "model_id": os.getenv("GLM_4_5_AIR_ID_OFFICIAL"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "glm-4.5": {
            "name": "glm-4.5",
            "api_url": os.getenv("GLM_4_5_URL_OFFICIAL"),
            "token": os.getenv("GLM_4_5_TOKEN_OFFICIAL"),
            "model_id": os.getenv("GLM_4_5_ID_OFFICIAL"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 120,      # 默认超时时间
        },
        "gemini-2.5-pro": {
            "name": "gemini-2.5-pro",
            "api_url": os.getenv("GEMINI_2.5_PRO_URL_TEMP"),
            "token": os.getenv("GEMINI_2.5_PRO_TOKEN_TEMP"),
            "model_id": os.getenv("GEMINI_2.5_PRO_ID_TEMP"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 120,      # 默认超时时间
        },
        "gemini-2.5-pro-yunwu":{
            "name": "gemini-2.5-pro-yunwu",
            "api_url": os.getenv("GEMINI_2.5_PRO_URL_YUNWU"),
            "token": os.getenv("GEMINI_2.5_PRO_TOKEN_YUNWU"),
            "model_id": os.getenv("GEMINI_2.5_PRO_ID_YUNWU"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "gemini-2.5-flash": {
            "name": "gemini-2.5-flash",
            "api_url": os.getenv("GEMINI_2.5_FLASH_URL_TEMP"),
            "token": os.getenv("GEMINI_2.5_FLASH_TOKEN_TEMP"),
            "model_id": os.getenv("GEMINI_2.5_FLASH_ID_TEMP"),
            "calling_style": "openai",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 60,      # 默认超时时间
        },
        "gpt-5": {
            "name": "gpt-5",
            "api_url": os.getenv("GPT_5_URL_TEMP"),
            "token": os.getenv("GPT_5_TOKEN_TEMP"),
            "model_id": os.getenv("GPT_5_ID_TEMP"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 180,      # 默认超时时间
        },
        "o3": {
            "name": "o3",
            "api_url": os.getenv("O3_URL_TEMP"),
            "token": os.getenv("O3_TOKEN_TEMP"),
            "model_id": os.getenv("O3_ID_TEMP"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 120,      # 默认超时时间
        },
        "claude-sonnet-4": {
            "name": "claude-sonnet-4",
            "api_url": os.getenv("CLAUDE_SONNET_4_URL_TEMP"),
            "token": os.getenv("CLAUDE_SONNET_4_TOKEN_TEMP"),
            "model_id": os.getenv("CLAUDE_SONNET_4_ID_TEMP"),
            "calling_style": "custom",
            "max_tokens": 0,    # 根据实际需要设置
            "timeout": 120,      # 默认超时时间
        }
    }
}

# GLM-4模型列表
GLM_4_MODEL_LIST = ["glm-4-plus", "glm-4-0520", "glm-4", "glm-4-air", "glm-4-airx", "glm-4-long", "glm-4-flashx", "glm-4-flash", "glm-zero-preview"]
GLM_4_MODEL_UPPER_LIST = ["GLM_4_PLUS", "GLM_4_0520", "GLM_4", "GLM_4_AIR", "GLM_4_AIRX", "GLM_4_LONG", "GLM_4_FLASHX", "GLM_4_FLASH", "GLM_ZERO_PREVIEW"]