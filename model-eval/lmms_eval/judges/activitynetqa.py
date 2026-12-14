"""ActivityNetQA judge protocol, response validation, and content-addressed cache."""
import ast
import hashlib
import json
import math
import os
import time
from pathlib import Path

DEFAULT_MODEL = "gpt-4o-2024-11-20"


def payload_for(question, answer, pred, max_tokens=64, model=DEFAULT_MODEL):
    messages = [
        {
            "role": "system",
            "content": "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs. "
            "Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:"
            "------"
            "##INSTRUCTIONS: "
            "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
            "- Consider synonyms or paraphrases as valid matches.\n"
            "- Evaluate the correctness of the prediction compared to the answer.",
        },
        {
            "role": "user",
            "content": f"Please evaluate the following video-based question-answer pair:\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {answer}\n"
            f"Predicted Answer: {pred}\n\n"
            "Provide your evaluation only as a yes/no and score where the score is an integer value between 0 and 5, with 5 indicating the highest meaningful match. "
            "Please generate the response in the form of a Python dictionary string with keys 'pred' and 'score', where value of 'pred' is  a string of 'yes' or 'no' and value of 'score' is in INTEGER, not STRING."
            "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
            "For example, your response should look like this: {'pred': 'yes', 'score': 4.8}.",
        },
    ]

    return {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}


def parse_score(review):
    try:
        parsed = ast.literal_eval(review.strip())
        pred = parsed["pred"].lower().strip()
        score = parsed["score"]
        if pred not in ("yes", "no") or isinstance(score, bool):
            raise ValueError("invalid prediction or score")
        if not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 5:
            raise ValueError("score must be a number in [0,5]")
        return [pred, int(score)]
    except (SyntaxError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Invalid ActivityNetQA judge response: {review!r}") from exc


def request_key(payload, endpoint):
    return hashlib.sha256(json.dumps({"endpoint": endpoint, "payload": payload},
        sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def get_eval(question, answer, pred, max_tokens=64, retries=5, *, model=None, cache_dir=None):
    import requests
    model = model or os.getenv("ACTIVITYNETQA_JUDGE_MODEL", DEFAULT_MODEL)
    endpoint = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
    payload = payload_for(question, answer, pred, max_tokens, model)
    key = request_key(payload, endpoint)
    directory = Path(cache_dir or os.getenv("ACTIVITYNETQA_JUDGE_CACHE", "outputs/activitynetqa-judge"))
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{key}.json"
    if target.exists():
        cached = json.loads(target.read_text())
        if cached.get("key") != key or cached.get("payload") != payload:
            raise ValueError(f"Invalid cache entry: {target}")
        parse_score(cached["content"])
        return cached["content"], cached["response_model"]
    # Save the generated prediction before the first network request.
    (directory / f"{key}.pending.json").write_text(json.dumps({"key":key,
        "question":question,"answer":answer,"pred":pred,"payload":payload}, ensure_ascii=False, indent=2))
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY; predictions are saved in the judge cache")
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.post(endpoint, headers={"Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"}, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"].strip()
            parse_score(content)
            entry = {"key":key,"payload":payload,"question":question,"answer":answer,"pred":pred,"content":content,
                "response_model":data.get("model",model),"raw_response":data}
            # A unique temporary file also supports separate evaluation workers.
            import tempfile
            with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False, suffix=".tmp") as f:
                json.dump(entry, f, ensure_ascii=False, indent=2)
                temporary = Path(f.name)
            temporary.replace(target)
            (directory / f"{key}.pending.json").unlink(missing_ok=True)
            return content, entry["response_model"]
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(5 * 2 ** attempt, 30))
    raise RuntimeError(f"ActivityNetQA judge failed after {retries} attempts; resume from {directory}") from last_error
