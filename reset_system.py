from __future__ import annotations

import argparse

from attendance_system import config
from attendance_system.embeddings import EmbeddingStore
from attendance_system.storage import AttendanceDB


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset embeddings, attendance logs, and optional runtime bundle.")
    parser.add_argument("--all", action="store_true", help="Clear both embeddings and attendance logs.")
    parser.add_argument("--attendance-only", action="store_true", help="Clear only attendance logs.")
    parser.add_argument("--users-only", action="store_true", help="Clear only registered users/embeddings.")
    parser.add_argument(
        "--factory-reset",
        action="store_true",
        help="Clear embeddings, attendance logs, and the imported runtime bundle.",
    )
    parser.add_argument("--force", action="store_true", help="Skip confirmation prompt.")
    args = parser.parse_args()

    if not any([args.all, args.attendance_only, args.users_only, args.factory_reset]):
        args.all = True

    if not args.force:
        choice = input("This will delete selected data. Type YES to continue: ").strip()
        if choice != "YES":
            print("Aborted.")
            return

    db = AttendanceDB(config.DATABASE_PATH)

    if args.all or args.attendance_only or args.factory_reset:
        db.clear_attendance()
        if config.ATTENDANCE_EXPORT_PATH.exists():
            config.ATTENDANCE_EXPORT_PATH.unlink()
        print("Attendance logs cleared.")

    if args.all or args.users_only or args.factory_reset:
        store = EmbeddingStore(config.EMBEDDINGS_PATH)
        store.clear()
        db.clear_users()
        print("Registered users and embeddings cleared.")

    if args.factory_reset and config.RUNTIME_BUNDLE_PATH.exists():
        config.RUNTIME_BUNDLE_PATH.unlink()
        print("Runtime bundle removed.")

    print("Reset complete.")


if __name__ == "__main__":
    main()
