#!/usr/bin/env python3
"""Score lmms-eval sample JSONL or resume a directory of cached judge requests."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model-eval"))
from lmms_eval.judges.activitynetqa import get_eval, parse_score, DEFAULT_MODEL


def record_from_sample(row):
    if "payload" in row and "question" in row:
        return {key:row[key] for key in ("question","answer","pred")}
    doc = row.get("doc", row)
    prediction = row.get("filtered_resps", row.get("resps", row.get("pred")))
    while isinstance(prediction, list):
        prediction = prediction[0]
    if not isinstance(prediction, str):
        raise ValueError("Sample has no prediction")
    return {"question": doc["question"], "answer": doc["answer"], "pred": prediction,
            "question_id": doc.get("question_id")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="JSONL samples or judge-cache directory")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--judge-model", default=DEFAULT_MODEL)
    p.add_argument("--retries", type=int, default=5)
    a = p.parse_args()
    if a.retries < 1:
        p.error("--retries must be positive")
    if a.input.is_dir():
        rows = [json.loads(f.read_text()) for f in sorted(a.input.glob("*.json"))]
        rows = [row for row in rows if isinstance(row,dict) and "key" in row and "payload" in row]
        rows = list({row["key"]:row for row in rows}.values())
    else:
        rows = [json.loads(s) for s in a.input.read_text().splitlines() if s.strip()]
    if not rows:
        p.error("no predictions to score")
    scored = []
    for row in rows:
        item = record_from_sample(row)
        review, response_model = get_eval(item["question"], item["answer"], item["pred"],
            retries=a.retries, model=a.judge_model, cache_dir=a.cache)
        correctness, score = parse_score(review)
        scored.append({**item, "Correctness":correctness,"score":score,
                       "review":review,"judge_model":response_model})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"judge_model":a.judge_model,"samples":len(scored),
        "accuracy":100 * sum(x["Correctness"] == "yes" for x in scored)/len(scored),
        "average_score":sum(x["score"] for x in scored)/len(scored),"results":scored},
        ensure_ascii=False, indent=2)+"\n")
    print(a.output)

if __name__ == "__main__":
    main()
