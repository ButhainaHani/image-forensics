import io
from fastapi.testclient import TestClient
from PIL import Image
from backend.main import app

client = TestClient(app)


def _create_sample_png(color=(120, 150, 200)):
    img = Image.new("RGB", (128, 128), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_health_and_upload_and_missing_file_404():
    health_res = client.get("/health")
    assert health_res.status_code == 200

    res = client.post(
        "/api/v1/upload",
        files={"file": ("sample.png", _create_sample_png(), "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert "file_id" in data

    missing_res = client.post("/api/v1/analyze/ela/nonexistent_file.png")
    assert missing_res.status_code == 404


def test_invalid_file_rejected_400():
    bad_file = io.BytesIO(b"not an image content")
    res = client.post(
        "/api/v1/upload",
        files={"file": ("notes.txt", bad_file, "text/plain")},
    )
    assert res.status_code == 400


def test_combined_analysis_and_history_end_to_end():
    upload_res = client.post(
        "/api/v1/upload",
        files={"file": ("e2e_test.png", _create_sample_png(), "image/png")},
    )
    assert upload_res.status_code == 200
    file_id = upload_res.json()["file_id"]

    combined_res = client.post(f"/api/v1/analyze/combined/{file_id}")
    assert combined_res.status_code == 200
    payload = combined_res.json()

    assert payload["file_id"] == file_id
    assert "job_id" in payload
    assert "ela" in payload
    assert "noise" in payload
    assert "frequency" in payload
    assert "combined_heatmap" in payload
    assert "details" in payload

    history_res = client.get("/api/v1/history")
    assert history_res.status_code == 200
    history_data = history_res.json()
    assert history_data["count"] >= 1
    assert any(item.get("file_id") == file_id for item in history_data["items"])