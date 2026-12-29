"""Cloud Hotword 分支的语言白名单与解析。

纯数据与纯函数，不依赖任何重模块；``cloud_hotword`` 对外继续 re-export
同一组名称，保持既有公开入口不变。
"""

SUPPORTED_LANGUAGES = {"zh", "en"}

LANGUAGE_ALIASES = {
    "chinese": "zh",
    "english": "en",
}


def resolve_language(language_code):
    """Resolve language code/alias to zh or en. Raises ValueError for unsupported."""
    lang = (language_code or "").lower().strip()
    lang_key = lang.split("-")[0].split("_")[0]
    lang_key = LANGUAGE_ALIASES.get(lang_key, lang_key)
    if lang_key not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Cloud hotword 分支仅支持中文(zh)和英文(en)，"
            f"当前语言 '{language_code}' 不支持。请使用本地模型分支处理其他语言。"
        )
    return lang_key
