from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_exposes_offline_mode_and_optional_llm() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_enabled"] is False
    # 默认没开 LLM，后端标记为 disabled。
    assert body["llm_backend"] == "disabled"
    assert body["analysis_mode"] == "offline-cpu"
