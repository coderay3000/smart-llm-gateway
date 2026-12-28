from collections import Counter
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.router import TieredRouter

DATASET_PATH = ROOT / "ml" / "dataset.csv"
MODEL_PATH = ROOT / "ml" / "router_model.joblib"

UNSEEN_PROBES: list[tuple[str, str]] = [
    ("Sort these customer records from newest to oldest", "code"),
    ("My laptop fan gets loud when watching movies", "chat"),
    ("If 5 notebooks cost 250 how much for 12 notebooks", "math"),
    ("Should I rent near campus or commute daily by bus", "reasoning"),
    ("Give me the essence of this long pasted transcript", "summary"),
    ("Draft a warm congratulatory note for my friend's new job", "creative"),
    ("Why is my join returning extra duplicate lines", "code"),
    ("A bicycle drops in value by 10 percent yearly find worth after 2 years", "math"),
]


def main() -> None:
    router = TieredRouter(model_path=MODEL_PATH, ml_confidence_threshold=0.55)

    total = 0
    correct = 0
    layers: Counter[str] = Counter()
    start = time.perf_counter()

    with DATASET_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = (row.get("text") or "").strip()
            expected = (row.get("label") or "").strip().lower()
            if not text or not expected:
                continue
            decision = router.route(text)
            total += 1
            layers[decision.layer] += 1
            if decision.route == expected:
                correct += 1

    elapsed_ms = (time.perf_counter() - start) * 1000
    avg_ms = elapsed_ms / max(total, 1)

    print(f"Dataset size      : {total}")
    print(f"ML model loaded   : {MODEL_PATH.exists()}")
    print(f"Tiered accuracy   : {correct}/{total} ({(correct / max(total, 1)) * 100:.2f}%)")
    print(f"Avg route latency : {avg_ms:.3f} ms/request")
    print(f"Layer breakdown   : {dict(layers)}\n")

    print("Unseen probe prompts:")
    probe_hits = 0
    for prompt, expected in UNSEEN_PROBES:
        d = router.route(prompt)
        ok = d.route == expected
        probe_hits += int(ok)
        mark = "PASS" if ok else "MISS"
        print(
            f"  [{mark}] expected={expected:<9} got={d.route:<9} "
            f"layer={d.layer:<26} conf={d.confidence:.2f} | {prompt}"
        )
    print(f"\nProbe score: {probe_hits}/{len(UNSEEN_PROBES)}")


if __name__ == "__main__":
    main()