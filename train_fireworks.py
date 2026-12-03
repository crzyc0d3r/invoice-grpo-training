"""Current Fireworks synchronous GRPO adapter; default invocation is a dry plan."""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path

from dataset import read_rows
from reward import score

COOKBOOK_VERSION = "2026.12.2.1"


def make_config(args, recipe, utils):
    return recipe.Config(
        log_path=str(args.log_dir), base_model="accounts/fireworks/models/qwen3-8b",
        dataset=str(args.data.resolve()), max_rows=200, epochs=1,
        completions_per_prompt=4, max_completion_tokens=256, temperature=1.0,
        max_seq_len=4096, output_model_id=args.output_model,
        trainer=utils.TrainerConfig(training_shape_id=args.training_shape),
        deployment=utils.DeployConfig(deployment_shape=args.deployment_shape,
                                      tokenizer_model="Qwen/Qwen3-8B",
                                      reset_prompt_cache="all", hot_load_transition_type="SYNC"),
        dcp_save_interval=50, cleanup_on_exit=True,
    )


def launch(config, recipe):
    # The default single-turn rollout calls the recipe's module-level reward.
    # @with_signals makes the upstream async main a synchronous lifecycle runner.
    previous = recipe.reward_fn
    recipe.reward_fn = score
    try:
        return recipe.main(config)
    finally:
        recipe.reward_fn = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/train.jsonl"))
    parser.add_argument("--output-model", default="invoice-extractor-v1")
    parser.add_argument("--training-shape", required=True, help="Account-supported training shape resource")
    parser.add_argument("--deployment-shape", required=True, help="Versioned deployment shape resource")
    parser.add_argument("--log-dir", type=Path, default=Path("artifacts/training-logs"))
    parser.add_argument("--submit", action="store_true", help="Create billable remote training resources")
    args = parser.parse_args()
    rows = read_rows(args.data)
    if "/versions/" not in args.deployment_shape:
        parser.error("--deployment-shape must include a pinned /versions/ resource")
    plan = {"mode": "submit" if args.submit else "dry-plan", "model": "Qwen3-8B", "prompts": len(rows),
            "used_prompts": min(200, len(rows)), "group_size": 4, "epochs": 1,
            "training_shape": args.training_shape, "deployment_shape": args.deployment_shape,
            "weight_sync": "after every optimizer step", "reward": "JSON schema only, not field correctness"}
    print(json.dumps(plan, indent=2))
    if not args.submit:
        return
    if not os.environ.get("FIREWORKS_API_KEY"):
        parser.error("Set FIREWORKS_API_KEY before --submit")
    if version("fireworks-training-cookbook") != COOKBOOK_VERSION:
        parser.error(f"Install fireworks-training-cookbook=={COOKBOOK_VERSION}")
    import training.recipes.rl_loop as recipe
    import training.utils as utils
    result = launch(make_config(args, recipe, utils), recipe)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
