"""Command-line interface.

Examples::

    python -m src.main --task pipeline
    python -m src.main --task pipeline --synthetic
    python -m src.main --task forecast --region NE --model prophet --horizon 168
    python -m src.main --task forecast --region BRA --model champion --horizon 168
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from src.config import SYNTHETIC_CONFIG, load_settings
from src.tasks import TASKS
from src.utils.logging_utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.main", description="Regional electricity load forecasting for Brazil (ONS/INMET/BCB)")
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--region", default=None, help="NOR, NE, SECO, SUL, BRA, all (SE/CO only with a documented proxy_split)")
    p.add_argument("--model", default=None, help="persistence_24, persistence_168, baseline, gbm, prophet, sarimax, champion, all")
    p.add_argument("--horizon", type=int, default=None, help="forecast horizon in hours (e.g. 24, 48, 168, 720, 2160)")
    p.add_argument("--start", default=None, help="start date (YYYY-MM-DD[ HH:MM]); history start or test-period start")
    p.add_argument("--end", default=None, help="end date; last hour of history used (forecast origin = end + 1h) or test-period end")
    p.add_argument("--config", default=None, help="path to a YAML config (default config/config.yaml)")
    p.add_argument("--data-path", default=None, help="override paths.data_dir")
    p.add_argument("--synthetic", action="store_true", help="use config/config.synthetic.yaml (generated data, labeled SYNTHETIC)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = args.config or (SYNTHETIC_CONFIG if args.synthetic else None)
    settings = load_settings(cfg_path, args.data_path)
    log = setup_logging(settings.logs_dir)
    log.info("task=%s config=%s mode=%s", args.task, settings.config_path, settings.data_label)
    t0 = time.perf_counter()
    try:
        result = TASKS[args.task](settings, region=args.region, model=args.model, horizon=args.horizon, start=args.start, end=args.end)
    except (FileNotFoundError, ValueError, KeyError) as err:
        log.error("task %s failed: %s", args.task, err)
        return 2
    log.info("task %s finished in %.1fs", args.task, time.perf_counter() - t0)
    print(json.dumps(result, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
