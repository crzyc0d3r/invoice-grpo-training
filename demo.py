"""Run local reward/evaluation examples and write an inspectable HTML report."""
import argparse
import html
import json
import statistics
from pathlib import Path

from dataset import read_rows, write_data
from evaluate import evaluate
from reward import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    train_path, eval_path = write_data(args.output)
    train, heldout = read_rows(train_path), read_rows(eval_path)
    valid = json.dumps({"vendor": "Example Supplier", "date": "2024-01-15", "amount": 1250, "currency": "USD"})
    candidates = ["Here is the JSON: " + valid, valid.replace('1250', '"1250"'), valid, valid]
    rewards = [score(text) for text in candidates]
    mean, std = statistics.mean(rewards), statistics.stdev(rewards)
    advantages = [(r - mean) / (std + 1e-8) for r in rewards]
    answers = iter(candidates)
    evaluation = evaluate(heldout[:4], lambda messages: next(answers))
    report = {"mode": "offline fixed examples; no model sampled or trained", "train_prompts": len(train),
              "eval_prompts": len(heldout), "reward_examples": rewards, "group_advantages": advantages,
              "evaluation": evaluation}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = "".join(f"<tr><td><pre>{html.escape(text)}</pre></td><td>{r:.1f}</td><td>{a:.3f}</td></tr>"
                   for text, r, a in zip(candidates, rewards, advantages))
    page = f"""<!doctype html><meta charset='utf-8'><title>Invoice GRPO reward walkthrough</title>
<style>body{{font:17px system-ui;max-width:1100px;margin:45px auto;padding:0 20px;color:#172535}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd6df;padding:12px;text-align:left}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}}a{{color:#125f9c}}</style>
<h1>Invoice GRPO reward walkthrough</h1><p>200 synthetic training prompts · 50 disjoint evaluation prompts · four fixed completion examples</p>
<p>This local run checks the data and reward pipeline. No language model was sampled, trained or evaluated; the example rates below are not model accuracy.</p>
<table><tr><th>Completion</th><th>Reward</th><th>Group advantage</th></tr>{rows}</table>
<p>The four fixed examples produce a {evaluation['schema_valid_rate']:.0%} schema-valid rate. Schema validity does not measure extraction correctness.</p>
<p><a href='report.json'>Machine-readable results</a> · <a href='train.jsonl'>Training prompts</a> · <a href='eval.jsonl'>Held-out prompts</a></p>
<p>The optional native adapter uses Fireworks Qwen3-8B and synchronizes rollout weights after each optimizer step. Remote training and inference have not been run.</p>"""
    (args.output / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "evaluation"}, indent=2))
    print(f"Preview: python -m http.server 8894 --bind 127.0.0.1 --directory {args.output}")


if __name__ == "__main__":
    main()
