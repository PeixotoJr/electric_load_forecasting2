"""HTTP download with cache, retries, timeout and logging."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import requests

from src.utils.logging_utils import get_logger

log = get_logger("data.download")


class DownloadError(RuntimeError):
    """Raised when a resource cannot be downloaded after all retries."""


def download_file(url: str, dest: Path, http_cfg: dict[str, Any], min_bytes: int = 1, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` unless a valid cached copy already exists.

    The file is written atomically (``.part`` then rename) so an interrupted
    download never leaves a truncated file that would be mistaken for cache.
    """
    if dest.exists() and dest.stat().st_size >= min_bytes and not force:
        log.info("cache hit: %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    retries = int(http_cfg.get("retries", 3))
    backoff = float(http_cfg.get("backoff_seconds", 2.0))
    headers = {"User-Agent": http_cfg.get("user_agent", "electric-load-forecasting")}
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s (attempt %d/%d)", url, attempt, retries)
            with requests.get(
                url,
                headers=headers,
                timeout=http_cfg.get("timeout_seconds", 120),
                verify=http_cfg.get("verify_ssl", True),
                stream=True,
            ) as resp:
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        fh.write(chunk)
            if tmp.stat().st_size < min_bytes:
                tmp.unlink(missing_ok=True)
                raise DownloadError(f"{url}: response smaller than {min_bytes} bytes")
            tmp.replace(dest)
            return dest
        except (requests.RequestException, DownloadError) as err:
            last_err = err
            log.warning("download failed (%s): %s", url, err)
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise DownloadError(f"Could not download {url}: {last_err}")


def get_json(url: str, http_cfg: dict[str, Any]) -> Any:
    """GET a JSON resource with the same retry policy as :func:`download_file`."""
    retries = int(http_cfg.get("retries", 3))
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": http_cfg.get("user_agent", "electric-load-forecasting")},
                timeout=http_cfg.get("timeout_seconds", 120),
                verify=http_cfg.get("verify_ssl", True),
            )
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as err:
            last_err = err
            log.warning("JSON request failed (%s): %s", url, err)
            if attempt < retries:
                time.sleep(float(http_cfg.get("backoff_seconds", 2.0)) * attempt)
    raise DownloadError(f"Could not fetch {url}: {last_err}")
