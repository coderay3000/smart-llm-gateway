import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "ml" / "dataset.csv"
MODEL_OUT_PATH = ROOT / "ml" / "router_model.joblib"
VALID_LABELS = ("chat", "code", "math", "reasoning", "summary", "creative")


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if not text or label not in VALID_LABELS:
                continue
            texts.append(text)
            labels.append(label)
    return texts, labels


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=5000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=2.0,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    texts, labels = load_dataset(DATASET_PATH)
    print(f"Loaded {len(texts)} samples across {len(set(labels))} classes.")

    counts = {lbl: labels.count(lbl) for lbl in VALID_LABELS}
    print("Class distribution:", counts)

    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, texts, labels, cv=cv, scoring="f1_macro")
    print(f"5-fold CV macro F1: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    eval_pipe = build_pipeline()
    eval_pipe.fit(x_train, y_train)
    preds = eval_pipe.predict(x_test)
    print("\nHoldout classification report (20% split):")
    print(classification_report(y_test, preds, labels=list(VALID_LABELS), digits=3))

    final_pipe = build_pipeline()
    final_pipe.fit(texts, labels)
    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_OUT_PATH)
    print(f"Saved trained router model to: {MODEL_OUT_PATH}")


if __name__ == "__main__":
    main()