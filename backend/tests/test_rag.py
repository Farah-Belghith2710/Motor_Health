import pytest

from app.routes.rag_chat import rag_service


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(rag_service, "api_key", None)


def test_offline_answer_uses_the_fault_guide(client):
    body = client.post(
        "/api/rag/query",
        json={"question": "What are the early signs of bearing wear?", "language": "en", "history": [], "active_prediction": None},
    ).json()
    assert "Offline mode" in body["answer"]
    assert body["sources"], "the default guide should match this question"
    assert body["sources"][0]["document"] == "motor_fault_guide.md"
    assert "Bearing" in body["sources"][0]["section"]
    assert all(s["document"] != "README.txt" for s in body["sources"])


def test_french_question_retrieves_french_sections(client):
    body = client.post(
        "/api/rag/query",
        json={"question": "Comment analyser une température moteur élevée ?", "language": "fr", "history": [], "active_prediction": None},
    ).json()
    assert "Mode hors ligne" in body["answer"]
    assert body["sources"][0]["section"] == "Surchauffe"


def test_prediction_context_steers_retrieval(client, samples):
    prediction = client.post("/api/predict", json=samples["surcharge"]["typical"]).json()
    body = client.post(
        "/api/rag/query",
        json={"question": "What should I check first?", "language": "en", "history": [], "active_prediction": prediction},
    ).json()
    assert body["sources"][0]["section"].startswith("Overload")
    assert "Overload" in body["answer"]


def test_explicit_question_topic_beats_the_attached_prediction(client, samples):
    prediction = client.post("/api/predict", json=samples["sain"]["typical"]).json()
    assert prediction["predicted_class"] == "sain"
    body = client.post(
        "/api/rag/query",
        json={"question": "What are the early signs of bearing wear?", "language": "en", "history": [], "active_prediction": prediction},
    ).json()
    assert "Bearing" in body["sources"][0]["section"]


def test_llm_failure_falls_back_to_offline(client, monkeypatch):
    monkeypatch.setattr(rag_service, "api_key", "invalid-key-for-test")

    class Boom:
        def __init__(self, *args, **kwargs):
            raise ConnectionError("network down")

    import groq

    monkeypatch.setattr(groq, "Groq", Boom)
    response = client.post(
        "/api/rag/query",
        json={"question": "Recommend a preventive maintenance checklist.", "language": "en", "history": [], "active_prediction": None},
    )
    assert response.status_code == 200
    assert "ConnectionError" in response.json()["answer"]
