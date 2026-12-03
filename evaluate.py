"""Score supplied completions or an explicitly selected live model."""
import argparse
import json
import os
from pathlib import Path

from dataset import read_rows
from reward import eval_content, score


def evaluate(rows: list[dict], complete) -> dict:
    results = []
    for row in rows:
        try:
            text = complete(row["messages"])
            reward = score(eval_content(text), row)
            results.append({"reward": reward, "completion": text, "error": None})
        except Exception as exc:
            # Keep failed requests in the denominator without exposing provider error bodies.
            results.append({"reward": 0.0, "completion": "", "error": type(exc).__name__})
    if not results:
        raise ValueError("Evaluation requires at least one row")
    return {"count": len(results), "schema_valid_rate": sum(r["reward"] == 1 for r in results) / len(results),
            "mean_reward": sum(r["reward"] for r in results) / len(results), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Explicit model/deployment resource")
    parser.add_argument("--provider", choices=["fireworks", "openrouter"], default="fireworks")
    parser.add_argument("--allow-inference", action="store_true", help="Issue billable requests")
    parser.add_argument("--output", type=Path, default=Path("artifacts/eval.json"))
    args = parser.parse_args()
    rows = read_rows(args.data)
    if not args.allow_inference:
        parser.error("Live evaluation requires --allow-inference")
    from openai import OpenAI
    key_name, url = ({"fireworks": ("FIREWORKS_API_KEY", "https://api.fireworks.ai/inference/v1"),
                      "openrouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")}[args.provider])
    client = OpenAI(api_key=os.environ[key_name], base_url=url, timeout=60, max_retries=0)

    def complete(messages):
        response = client.chat.completions.create(model=args.model, messages=messages,
                                                   temperature=0, max_tokens=512)
        if response.choices[0].finish_reason != "stop":
            raise ValueError("Completion did not finish normally")
        return response.choices[0].message.content

    result = evaluate(rows, complete)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
