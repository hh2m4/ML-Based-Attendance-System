from __future__ import annotations

import atexit
import time

from flask import Flask, Response, jsonify, render_template, request, send_file

from attendance_system import CameraRecognitionService, FaceEngine, AttendanceDB
from attendance_system import config

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

face_engine = FaceEngine()
db = AttendanceDB(config.DATABASE_PATH)
db.sync_users(face_engine.user_summary())
camera_service = CameraRecognitionService(face_engine, db)
camera_service.start()


@atexit.register
def _cleanup() -> None:
    camera_service.stop()


@app.context_processor
def inject_globals():
    return {
        "app_title": config.APP_TITLE,
    }


@app.route("/")
def index():
    return render_template("index.html", title="Dashboard")


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = camera_service.get_jpeg_frame()
            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/register")
def register_page():
    return render_template("register.html", title="Register User")


@app.route("/history")
def history_page():
    attendance_date = request.args.get("date", "").strip() or None
    user_id = request.args.get("user_id", "").strip() or None
    rows = db.get_history(attendance_date=attendance_date, user_id=user_id, limit=1000)
    return render_template(
        "history.html",
        title="Attendance History",
        rows=rows,
        selected_date=attendance_date or "",
        selected_user_id=user_id or "",
    )


@app.route("/users")
def users_page():
    summaries = face_engine.user_summary()
    db_users = {item["user_id"]: item for item in db.get_registered_users()}
    merged = []
    for summary in summaries:
        db_row = db_users.get(summary["user_id"], {})
        merged.append(
            {
                "user_id": summary["user_id"],
                "display_name": summary["display_name"],
                "sample_count": summary["sample_count"],
                "created_at": db_row.get("created_at", ""),
            }
        )
    return render_template("users.html", title="Registered Users", users=merged)


@app.route("/export/attendance.csv")
def export_attendance():
    output_path = db.export_csv(config.ATTENDANCE_EXPORT_PATH)
    return send_file(output_path, as_attachment=True, download_name="attendance_export.csv")


@app.route("/api/status")
def api_status():
    payload = camera_service.get_status()
    payload["today_attendance_count"] = db.today_count()
    payload["user_summaries"] = face_engine.user_summary()
    payload["runtime_bundle"] = face_engine.runtime_bundle.metadata_summary()
    return jsonify(payload)


@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json(silent=True) or request.form
    user_id = str(data.get("user_id", "")).strip()
    display_name = str(data.get("display_name", "")).strip() or user_id
    target = int(data.get("sample_target", config.REGISTRATION_SAMPLE_TARGET))
    try:
        status = camera_service.start_registration(user_id=user_id, display_name=display_name, target=target)
        return jsonify({"ok": True, "registration": status})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/register_status")
def api_register_status():
    return jsonify(camera_service.get_registration_status())


@app.route("/health")
def health():
    return jsonify({"ok": True, "message": "running"})


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True, use_reloader=False)
