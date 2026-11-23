from __future__ import annotations

import re


def render_template(template: str, mapping: dict[str, str]) -> str:
    result = template
    for key, value in mapping.items():
        result = result.replace("{" + key + "}", value)
    # Fail if unresolved simple placeholders remain (ignore JSON blocks already rendered)
    remaining = re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", result)
    if remaining:
        raise KeyError(f"Unresolved placeholders: {remaining}")
    return result


def split_system_user(template: str) -> tuple[str, str]:
    if "USER\n" not in template:
        raise ValueError("Prompt template must contain USER section")
    system_part, user_part = template.split("USER\n", 1)
    system = system_part.replace("SYSTEM\n", "", 1).strip()
    return system, user_part.strip()
