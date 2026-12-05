from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from attendance_system import config
from attendance_system.embeddings import EmbeddingStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the current embeddings store so it can be refined in Colab."
    )
    parser.add_argument("--output", required=True, help="Destination path for the copied embeddings.pkl file.")
    args = parser.parse_args()

    store = EmbeddingStore(config.EMBEDDINGS_PATH)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if not config.EMBEDDINGS_PATH.exists():
        store.save()

    shutil.copy2(config.EMBEDDINGS_PATH, output)
    print(f"Embeddings exported to: {output}")
    print(f"Users: {len(store.user_summary())}")
    print(f"Total embeddings: {store.record_count()}")


if __name__ == "__main__":
    main()
