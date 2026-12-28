from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

RouteType = Literal["chat", "code", "math", "reasoning", "summary", "creative"]

DEFAULT_MODEL_PATH = Path("ml/router_model.joblib")

CODE_RE = re.compile(
    r"```"
    r"|\b(traceback|exception|syntaxerror|typeerror|valueerror|importerror|attributeerror"
    r"|segfault|segmentation fault|stack trace|nullpointer)\b"
    r"|\b(python|c\+\+|cpp|java|javascript|typescript|sql|fastapi|django|flask|pandas|numpy"
    r"|react|docker|kubernetes|git|bash|powershell|regex|dockerfile|yaml|api|endpoint"
    r"|debug|refactor|compile|algorithm|leetcode|time complexity|big o)\b"
    r"|\b(def\s+\w+\s*\(|class\s+\w+\s*[:\(]|from\s+\S+\s+import\s+|#include\s*<"
    r"|select\s+.+\s+from\s+|insert\s+into\s+|create\s+table\s+)",
    re.IGNORECASE,
)

MATH_RE = re.compile(
    r"\b(calculate|compute|solve for|derivative|integral|differentiate|matrix|determinant"
    r"|eigenvalue|probability|permutation|combination|variance|standard deviation|mean|median"
    r"|logarithm|factorial|quadratic|equation|inequality|theorem|hypotenuse|trigonometry"
    r"|sin\(|cos\(|tan\(|sqrt|hisab|root nikalo)\b"
    r"|\b\d+(\.\d+)?\s*[\+\*/\^]\s*\d+(\.\d+)?"
    r"|\d+\s*%\s*of\s*\d+"
    r"|\b[a-z]\s*[\+\-\*]\s*\d+\s*=",
    re.IGNORECASE,
)

SUMMARY_RE = re.compile(
    r"\b(summarize|summarise|summary|tl;dr|tldr|key points|bullet points|takeaways"
    r"|condense|shorten this|notes from|extract action items|saar|sankshipt)\b",
    re.IGNORECASE,
)

CREATIVE_RE = re.compile(
    r"\b(write an email|draft an email|draft a message|email draft|cover letter"
    r"|linkedin post|blog post|instagram caption|story about|write a poem|write a script"
    r"|youtube script|tweet|twitter thread|slogan|tagline|essay on|speech on|bio for)\b",
    re.IGNORECASE,
)

REASONING_RE = re.compile(
    r"\b(trade-?offs?|pros and cons|system design|architecture|step[- ]by[- ]step"
    r"|compare\s+.+\s+(and|vs|with)|difference between|which is better|root cause"
    r"|evaluate|analyze|critique|strategy for|prove that)\b",
    re.IGNORECASE,
)

RULE_ORDER: list[tuple[RouteType, re.Pattern[str]]] = [
    ("code", CODE_RE),
    ("math", MATH_RE),
    ("summary", SUMMARY_RE),
    ("creative", CREATIVE_RE),
    ("reasoning", REASONING_RE),
]

STRONG_ROUTES: set[RouteType] = {"code", "math", "reasoning"}


@dataclass
class RouteDecision:
    route: RouteType
    layer: str
    confidence: float


class TieredRouter:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        ml_confidence_threshold: float = 0.55,
    ):
        self.model_path = Path(model_path)
        self.ml_confidence_threshold = ml_confidence_threshold
        self._ml_pipeline = None
        self._load_attempted = False

    def _load_model(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        if not self.model_path.exists():
            return
        try:
            import joblib

            self._ml_pipeline = joblib.load(self.model_path)
        except Exception:
            self._ml_pipeline = None

    def route(self, text: str) -> RouteDecision:
        cleaned = (text or "").strip()

        # Layer 1: deterministic rules (0 ms, 0 tokens)
        for route_name, pattern in RULE_ORDER:
            if pattern.search(cleaned):
                return RouteDecision(route=route_name, layer="rule_engine", confidence=1.0)

        # Layer 2: optional local TF-IDF + LogisticRegression classifier
        self._load_model()
        if self._ml_pipeline is not None:
            probs = self._ml_pipeline.predict_proba([cleaned])[0]
            classes = self._ml_pipeline.classes_
            best_idx = int(probs.argmax())
            confidence = float(probs[best_idx])
            predicted = str(classes[best_idx])

            if confidence >= self.ml_confidence_threshold and predicted in (
                "chat",
                "code",
                "math",
                "reasoning",
                "summary",
                "creative",
            ):
                return RouteDecision(
                    route=predicted,  # type: ignore[arg-type]
                    layer="ml_classifier",
                    confidence=round(confidence, 4),
                )

            if len(cleaned) > 400:
                return RouteDecision(
                    route="reasoning",
                    layer="ml_low_confidence_fallback",
                    confidence=round(confidence, 4),
                )

        return RouteDecision(route="chat", layer="default_fallback", confidence=0.5)


def provider_order_for_route(route: RouteType) -> list[str]:
    """Strong routes hit Gemini first; fast routes hit Groq first."""
    if route in STRONG_ROUTES:
        return ["gemini", "groq"]
    return ["groq", "gemini"]