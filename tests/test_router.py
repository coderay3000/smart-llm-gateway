import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.router import TieredRouter, provider_order_for_route


class LowConfidencePipeline:
    classes_ = ["chat", "code", "math", "reasoning", "summary", "creative"]

    def predict_proba(self, _items):
        import numpy as np

        return np.array([[0.20, 0.16, 0.16, 0.16, 0.16, 0.16]])


@pytest.mark.parametrize(
    ("prompt", "expected_route"),
    [
        ("mera sql query slow hai index kaise lagau", "code"),
        ("Fix this TypeError in my function", "code"),
        ("solve 45 * 18", "math"),
        ("Calculate derivative of x^3", "math"),
        ("summarize these meeting notes", "summary"),
        ("is text ke key points batao", "summary"),
        ("write an email to my manager", "creative"),
        ("draft a linkedin post for launch", "creative"),
        ("What are the trade-offs of microservices?", "reasoning"),
        ("Compare Redis and Memcached", "reasoning"),
    ],
)
def test_rule_engine_routes(tmp_path, prompt, expected_route):
    router = TieredRouter(model_path=tmp_path / "missing.joblib")
    decision = router.route(prompt)
    assert decision.route == expected_route
    assert decision.layer == "rule_engine"
    assert decision.confidence == 1.0


def test_default_fallback_without_ml_model(tmp_path):
    router = TieredRouter(model_path=tmp_path / "missing.joblib")
    decision = router.route("good evening friend")
    assert decision.route == "chat"
    assert decision.layer == "default_fallback"


def test_ml_classifier_layer(tmp_path):
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    texts = [
        "hello buddy",
        "good morning pal",
        "nice weather outside",
        "congratulations warm wishes card",
        "heartfelt farewell speech",
        "catchy headline branding blurb",
        "condense transcript gist",
        "digest report highlights",
        "brief recap essence",
    ]
    labels = [
        "chat",
        "chat",
        "chat",
        "creative",
        "creative",
        "creative",
        "summary",
        "summary",
        "summary",
    ]
    pipe.fit(texts, labels)
    model_path = tmp_path / "tiny_router.joblib"
    joblib.dump(pipe, model_path)

    router = TieredRouter(model_path=model_path, ml_confidence_threshold=0.40)
    decision = router.route("catchy branding headline")
    assert decision.route == "creative"
    assert decision.layer == "ml_classifier"
    assert decision.confidence >= 0.40


def test_ml_low_confidence_long_prompt_falls_back_to_reasoning(tmp_path):
    model_path = tmp_path / "low_conf.joblib"
    joblib.dump(LowConfidencePipeline(), model_path)

    router = TieredRouter(model_path=model_path, ml_confidence_threshold=0.55)
    long_prompt = " ".join(["plainword"] * 80)  # > 400 chars, no regex hit
    decision = router.route(long_prompt)
    assert decision.route == "reasoning"
    assert decision.layer == "ml_low_confidence_fallback"


def test_provider_order_for_route():
    assert provider_order_for_route("code") == ["gemini", "groq"]
    assert provider_order_for_route("math") == ["gemini", "groq"]
    assert provider_order_for_route("reasoning") == ["gemini", "groq"]
    assert provider_order_for_route("chat") == ["groq", "gemini"]
    assert provider_order_for_route("summary") == ["groq", "gemini"]
    assert provider_order_for_route("creative") == ["groq", "gemini"]
