from __future__ import annotations

import argparse
from pathlib import Path

from attendance_system.embeddings import EmbeddingStore
from attendance_system.storage import AttendanceDB


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import an embeddings.pkl file into the local runtime project. This is optional if you plan to enroll users only through the webcam UI."
    )
    parser.add_argument("--source", required=True, help="Path to the source embeddings.pkl file.")
    parser.add_argument(
        "--mode",
        choices=["replace", "merge"],
        default="replace",
        help="Replace or merge into the local store.",
    )
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        raise SystemExit(f"Source file not found: {source}")

    store = EmbeddingStore()
    db = AttendanceDB()
    if args.mode == "replace":
        store.replace_with(source)
        db.clear_users()
        print(f"Replaced local embeddings with: {source}")
    else:
        added = store.merge_from(source)
        print(f"Merged {added} embeddings from: {source}")

    db.sync_users(store.user_summary())
    print(f"Users available: {len(store.user_summary())}")
    print(f"Total embeddings: {store.record_count()}")


if __name__ == "__main__":
    main()
