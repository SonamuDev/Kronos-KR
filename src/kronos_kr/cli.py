"""CLI entrypoint for Kronos-KR."""

from __future__ import annotations

import argparse
from pathlib import Path

from .publisher import publish_to_site_repo, run_universe_forecast


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Kronos-base Monte Carlo K-line forecast on Korean stock market assets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/universe.json"),
        help="Path to universe configuration JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/forecasts.json"),
        help="Output forecast JSON file path.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override (e.g. cuda:0 or cpu). Defaults to auto-detect.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override total Monte Carlo sample paths per asset.",
    )
    parser.add_argument(
        "--site-repo",
        type=Path,
        default=None,
        help="Optional path to sonamudev-website clone to copy data/forecasts.json into.",
    )
    parser.add_argument(
        "--git-push-site",
        action="store_true",
        help="Automatically commit and push data/forecasts.json inside --site-repo.",
    )
    args = parser.parse_args()

    run_universe_forecast(
        config_path=args.config,
        output_path=args.output,
        device=args.device,
        override_samples=args.samples,
    )

    if args.site_repo is not None:
        publish_to_site_repo(
            forecast_json=args.output,
            site_repo_dir=args.site_repo,
            git_push=args.git_push_site,
        )


if __name__ == "__main__":
    main()
