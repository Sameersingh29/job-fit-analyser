"""Shared lenient coercion helpers for LLM-produced field values.

Used by both schema modules: whatever the model formats oddly (dict entries,
bools as strings, stray numbers, None) is coerced or dropped so every unlisted
field ends up as null or [].
"""

from __future__ import annotations

from pydantic import BaseModel

__all__ = [
    "coerce_str",
    "coerce_bool",
    "coerce_str_list",
    "coerce_obj_list",
]

_STRING_KEYS = ("name", "skill", "degree", "title", "technology", "issuer", "value", "text")


def coerce_str(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        for key in _STRING_KEYS:
            if key in value:
                return coerce_str(value[key])
        return None
    return str(value)


def coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "y", "1"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def coerce_str_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = coerce_str(item)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def coerce_obj_list(value: object, model: type[BaseModel], str_key: str) -> list[BaseModel]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    items: list[BaseModel] = []
    for item in value:
        if isinstance(item, model):
            items.append(item)
        elif isinstance(item, dict):
            items.append(model.model_validate(item))
        elif isinstance(item, str):
            items.append(model.model_validate({str_key: item}))
    return items