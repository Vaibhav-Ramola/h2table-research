import json
from experiment import parse_prediction, exact_match

with open("runs/smoke.jsonl") as f:
    gold = {
        sample["id"]: sample
        for sample in map(json.loads, f)
    }

with open("runs/smoke_preds.jsonl") as f:
    predictions = list(map(json.loads, f))

for pred in predictions:
    sample = gold[pred["id"]]
    parsed = parse_prediction(pred["prediction"])

    if parsed is None:
        status = "PARSE FAILURE"
    elif not exact_match(
        pred["prediction"], sample["answer"]
    ):
        status = "INCORRECT ANSWER"
    else:
        continue

    print("=" * 70)
    print("Status:", status)
    print("ID:", pred["id"])
    print("Mode:", pred["mode"])
    print("Depth:", sample["depth"])
    print("Question:", sample["question"])
    print("Gold answer:", sample["answer"])
    print("Raw prediction:", repr(pred["prediction"]))
    print("Parsed answer:", parsed)
    print("Generated tokens:", pred["generated_tokens"])