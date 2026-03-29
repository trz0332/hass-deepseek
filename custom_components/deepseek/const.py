"""Constants for the DeepSeek AI integration."""

from __future__ import annotations

import logging
from typing import Final

from homeassistant.core import HomeAssistant

# Import llm for API constants
try:
    from homeassistant.helpers import llm
    LLM_API_ASSIST = llm.LLM_API_ASSIST
    DEFAULT_INSTRUCTIONS_PROMPT = llm.DEFAULT_INSTRUCTIONS_PROMPT
except ImportError:
    # Fallback values if llm module is not available
    LLM_API_ASSIST = "assist"
    DEFAULT_INSTRUCTIONS_PROMPT = "你是一个有用的AI助手，请根据用户的问题提供准确、有帮助的回答。"

_LOGGER = logging.getLogger(__name__)
LOGGER = _LOGGER  # 为了向后兼容，提供不带下划线的版本


def get_localized_name(hass: HomeAssistant, zh_name: str, en_name: str) -> str:
    """根据Home Assistant语言设置返回本地化名称."""
    language = hass.config.language

    # 中文语言代码列表
    chinese_languages = ["zh", "zh-cn", "zh-hans", "zh-hant", "zh-tw", "zh-hk"]

    if language and language.lower() in chinese_languages:
        return zh_name
    else:
        return en_name

# Domain
DOMAIN: Final = "deepseek"

# API Configuration
DEEPSEEK_API_BASE: Final = "https://api.deepseek.com"
DEEPSEEK_CHAT_URL: Final = f"{DEEPSEEK_API_BASE}/chat/completions"

# Timeout
DEFAULT_REQUEST_TIMEOUT: Final = 30000  # milliseconds
TIMEOUT_SECONDS: Final = 30

# Configuration Keys
CONF_API_KEY: Final = "api_key"
CONF_API_URL: Final = "api_url"  # 自定义API URL
CONF_CHAT_MODEL: Final = "chat_model"
CONF_MAX_TOKENS: Final = "max_tokens"
CONF_PROMPT: Final = "prompt"
CONF_TEMPERATURE: Final = "temperature"
CONF_TOP_P: Final = "top_p"
CONF_TOP_K: Final = "top_k"
CONF_LLM_HASS_API: Final = "llm_hass_api"
CONF_RECOMMENDED: Final = "recommended"
CONF_MAX_HISTORY_MESSAGES: Final = "max_history_messages"

# Recommended Values for Conversation
RECOMMENDED_CHAT_MODEL: Final = "deepseek-chat"
RECOMMENDED_TEMPERATURE: Final = 0.7
RECOMMENDED_TOP_P: Final = 0.95
RECOMMENDED_TOP_K: Final = 50
RECOMMENDED_MAX_TOKENS: Final = 2048
RECOMMENDED_MAX_HISTORY_MESSAGES: Final = 30  # Keep last 30 messages for continuous conversation

# Default Names
DEFAULT_TITLE: Final = "DeepSeek AI"
DEFAULT_CONVERSATION_NAME: Final = "DeepSeek对话助手"
DEFAULT_CONVERSATION_NAME_EN: Final = "DeepSeek Assistant"

# Available Models
DEEPSEEK_CHAT_MODELS: Final = [
    "deepseek-chat",           # DeepSeek Chat (推荐)
    "deepseek-coder",          # DeepSeek Coder
    "deepseek-reasoner",       # DeepSeek Reasoner
]

# Error Messages
ERROR_GETTING_RESPONSE: Final = "获取响应时出错"
ERROR_INVALID_API_KEY: Final = "API密钥无效"
ERROR_CANNOT_CONNECT: Final = "无法连接到DeepSeek服务"

# Recommended Options
RECOMMENDED_CONVERSATION_OPTIONS: Final = {
    CONF_RECOMMENDED: True,
    CONF_LLM_HASS_API: LLM_API_ASSIST,
    CONF_PROMPT: DEFAULT_INSTRUCTIONS_PROMPT,
    CONF_CHAT_MODEL: RECOMMENDED_CHAT_MODEL,
    CONF_TEMPERATURE: RECOMMENDED_TEMPERATURE,
    CONF_TOP_P: RECOMMENDED_TOP_P,
    CONF_TOP_K: RECOMMENDED_TOP_K,
    CONF_MAX_TOKENS: RECOMMENDED_MAX_TOKENS,
    CONF_MAX_HISTORY_MESSAGES: RECOMMENDED_MAX_HISTORY_MESSAGES,
}