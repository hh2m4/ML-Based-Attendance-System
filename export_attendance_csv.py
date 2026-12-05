from __future__ import annotations

import argparse
from pathlib import Path

from attendance_system import config
from attendance_system.storage import AttendanceDB


def main() -> None:
    parser = argparse.ArgumentParser(description="Export attendance history to CSV.")
    parser.add_argument("--output", default=str(config.ATTENDANCE_EXPORT_PATH), help="Output CSV path.")
    args = parser.parse_args()

    db = AttendanceDB(config.DATABASE_PATH)
    output = db.export_csv(Path(args.output))
    print(f"CSV exported to: {output}")


if __name__ == "__main__":
    main()
