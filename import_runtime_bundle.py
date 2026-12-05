from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from attendance_system import config
from attendance_system.runtime_bundle import RuntimeBundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a Colab-generated runtime bundle into the local project.")
    parser.add_argument("--source", required=True, help="Path to runtime_bundle.pkl generated in Colab.")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Source file not found: {source}")

    config.RUNTIME_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, config.RUNTIME_BUNDLE_PATH)

    bundle = RuntimeBundle(config.RUNTIME_BUNDLE_PATH)
    summary = bundle.metadata_summary()
    print(f"Runtime bundle copied to: {config.RUNTIME_BUNDLE_PATH}")
    print(f"Loaded: {summary['loaded']}")
    print(f"Source: {summary['source']}")
    print(f"Feature dimension: {summary['feature_dim']}")
    if bundle.threshold is not None:
        print(f"Recommended threshold: {bundle.threshold:.3f}")


if __name__ == "__main__":
    main()
