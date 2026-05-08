from __future__ import annotations

import re
from typing import Iterable

_ALIAS_MAP = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "reactjs": "React",
    "react js": "React",
    "react": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "react router": "React Router",
    "react query": "React Query",
    "react hook form": "React Hook Form",
    "redux toolkit": "Redux Toolkit",
    "testing library": "Testing Library",
    "storybook": "Storybook",
    "accessibility": "Accessibility",
    "design tokens": "Design Tokens",
    "code splitting": "Code Splitting",
    "lighthouse": "Lighthouse",
    "tanstack table": "TanStack Table",
    "data visualization": "Data Visualization",
    "next js": "Next.js",
    "nextjs": "Next.js",
    "vite": "Vite",
    "vitest": "Vitest",
    "zod": "Zod",
    "css modules": "CSS Modules",
    "tailwind": "Tailwind CSS",
    "tailwind css": "Tailwind CSS",
    "performance": "Performance",
    "forms": "Forms",
    "url state": "URL State",
    "d3": "D3",
    "recharts": "Recharts",
    "scss": "SCSS",
    "sass": "Sass",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.+/#-][a-z0-9]+)*", re.IGNORECASE)


def _lookup_key(skill: str) -> str:
    cleaned = skill.strip().lower()
    cleaned = cleaned.replace("/", " ")
    cleaned = cleaned.replace("+", " ")
    cleaned = cleaned.replace("#", " ")
    cleaned = cleaned.replace(".", " ")
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _default_display_name(skill: str) -> str:
    tokens = _TOKEN_RE.findall(skill.strip())
    if not tokens:
        return skill.strip()

    display_tokens: list[str] = []
    for token in tokens:
        lowered = token.lower()
        if lowered in {"css", "html", "http", "https", "api", "ui", "ux", "sql", "json", "xml", "csv", "d3", "jwt", "spa", "ssr", "csr", "seo", "etl", "ml", "ai", "nlp", "scss", "sass"}:
            display_tokens.append(lowered.upper())
        elif lowered in {"js", "ts", "rx", "vm"}:
            display_tokens.append(lowered.upper())
        elif lowered == "node":
            display_tokens.append("Node.js")
        elif lowered == "next":
            display_tokens.append("Next.js")
        else:
            display_tokens.append(token[:1].upper() + token[1:].lower())
    return " ".join(display_tokens)


def normalize_skill(skill: str | None) -> str:
    if skill is None:
        return ""
    raw = str(skill).strip()
    if not raw:
        return ""
    key = _lookup_key(raw)
    if not key:
        return ""
    if key in _ALIAS_MAP:
        return _ALIAS_MAP[key]
    compact_key = key.replace(" ", "")
    if compact_key in _ALIAS_MAP:
        return _ALIAS_MAP[compact_key]
    return _default_display_name(raw)


def normalize_skill_list(skills: Iterable[str | None] | None) -> list[str]:
    if not skills:
        return []
    normalized: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        canonical = normalize_skill(skill)
        if not canonical:
            continue
        key = canonical.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(canonical)
    return normalized
