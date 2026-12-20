"""Settings loader: YAML file + environment overrides. Plain dict-backed, no component imports it except the pipeline/CLI."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass
class Settings:
    raw: dict[str, Any]
    root: Path

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def path(self, dotted: str) -> Path:
        p = Path(self.get(dotted))
        return p if p.is_absolute() else self.root / p

    @property
    def nvd_api_key(self) -> Optional[str]:
        return os.environ.get("NVD_API_KEY") or None

    @property
    def anthropic_api_key(self) -> Optional[str]:
        return os.environ.get("ANTHROPIC_API_KEY") or None

    @property
    def llm_model(self) -> str:
        return os.environ.get("TGRAG_LLM_MODEL") or self.get("llm.model", "claude-sonnet-5-5")


def load_settings(path: Optional[Path] = None, overrides: Optional[dict] = None) -> Settings:
    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(path) if path else root / "config" / "settings.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Settings(raw, root)
