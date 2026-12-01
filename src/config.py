"""Configuration loading with `extends` inheritance and path resolution."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
SYNTHETIC_CONFIG = PROJECT_ROOT / "config" / "config.synthetic.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``.

    Lists and scalars in ``override`` replace those in ``base``.
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("extends", None)
    if parent:
        parent_path = (path.parent / parent).resolve()
        data = deep_merge(_load_yaml(parent_path), data)
    return data


@dataclass
class Settings:
    """Resolved project settings."""

    raw: dict[str, Any]
    root: Path = PROJECT_ROOT
    regions: dict[str, Any] = field(default_factory=dict)
    stations: pd.DataFrame = field(default_factory=pd.DataFrame)
    config_path: Path | None = None

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    # --- paths -------------------------------------------------------------
    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def data_dir(self) -> Path:
        return self.path("data_dir")

    @property
    def reports_dir(self) -> Path:
        return self.path("reports_dir")

    @property
    def models_dir(self) -> Path:
        return self.path("models_dir")

    @property
    def logs_dir(self) -> Path:
        return self.path("logs_dir")

    def layer(self, name: str) -> Path:
        """Return a data layer directory (raw, processed, features, forecasts, cache)."""
        d = self.data_dir / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def report_subdir(self, name: str) -> Path:
        d = self.reports_dir / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def is_synthetic(self) -> bool:
        return self.raw["data"]["mode"] == "synthetic"

    @property
    def data_label(self) -> str:
        return "SYNTHETIC DATA" if self.is_synthetic else "REAL DATA"

    # --- regions -----------------------------------------------------------
    @property
    def base_series(self) -> list[str]:
        return list(self.regions["series"].keys())

    @property
    def all_series(self) -> list[str]:
        return self.base_series + list(self.regions.get("aggregate", {}).keys())

    def series_name(self, sid: str) -> str:
        if sid in self.regions["series"]:
            return self.regions["series"][sid]["name"]
        if sid in self.regions.get("aggregate", {}):
            return self.regions["aggregate"][sid]["name"]
        proxy = self.regions.get("proxy_split", {})
        if sid in (proxy.get("shares") or {}):
            return f"{self.regions['output_regions'][sid]['label']} (proxy)"
        return sid


def load_settings(config_path: str | Path | None = None, data_dir: str | Path | None = None) -> Settings:
    """Load the YAML configuration, regions and stations into a :class:`Settings`."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = _load_yaml(path)
    if data_dir is not None:
        raw.setdefault("paths", {})["data_dir"] = str(Path(data_dir).resolve())
    settings = Settings(raw=raw, config_path=path)
    with open(settings.path("regions_file"), encoding="utf-8") as fh:
        settings.regions = yaml.safe_load(fh)
    stations = pd.read_csv(settings.path("stations_file"), dtype={"station_id": str})
    stations["active"] = stations["active"].astype(str).str.lower().eq("true")
    settings.stations = stations
    for d in (settings.data_dir, settings.reports_dir, settings.models_dir, settings.logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return settings
