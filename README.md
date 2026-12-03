# Invoice GRPO training

Build a prompts-only invoice extraction dataset, score model completions with a
three-level JSON reward, and connect the task to a native Fireworks GRPO training
loop for Qwen3-8B. The local walkthrough runs without API keys or GPUs and produces
an HTML report. Remote training is an explicit separate command.

The reward gives 0 for invalid JSON, 0.5 for valid JSON with a schema mismatch,
and 1 for an object containing string `vendor`, `date`, `currency`, and numeric
`amount`, with no extra fields. Booleans are not numbers. Duplicate keys and
nonstandard `NaN`/`Infinity` constants are rejected. A finite amount is required.
Dates and currencies are strings without format or enum restrictions, matching
the reference task's schema. **Schema validity does not prove that the extracted
values are correct.** Plausible but fabricated invoice fields can earn full reward.

## Code map

| File | Responsibility |
| --- | --- |
| `reward.py` | Schema, strict JSON parsing, tiered scoring, and evaluation-only thinking-block removal. |
| `dataset.py` | Generates 200 synthetic training prompts and 50 disjoint evaluation prompts; validates prompt-only rows. |
| `evaluate.py` | Shared evaluation with request failures kept in the denominator; optional explicit Fireworks/OpenRouter inference. |
| `train_fireworks.py` | Dry training plan and optional pinned native synchronous GRPO adapter with task reward injection. |
| `demo.py` | Runs four fixed examples, computes sample-standard-deviation group advantages, and writes HTML/JSON results. |
| `test_pipeline.py` | Offline parsing, schema, split, reasoning, error-denominator and reward-adapter checks. |
| `requirements.txt` | Local dependency. |
| `requirements-native.txt` | Additional pinned cookbook and inference dependencies for remote execution. |

```mermaid
flowchart LR
    D[Synthetic invoice prompts] --> T[Training JSONL: 200]
    D --> E[Held-out JSONL: 50]
    T --> G[Native Qwen3-8B group sampling]
    G --> R[JSON parse + schema reward]
    R --> U[GRPO optimizer step]
    U --> W[Sync weights and reset prompt cache]
    W --> G
    E --> V[Explicit live evaluation]
    V --> R
    F[Four fixed local examples] --> L[Offline reward walkthrough]
    L --> H[HTML + JSON report]
```

## Local run

Python 3.11 or newer:

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
python -m http.server 8894 --bind 127.0.0.1 --directory artifacts
```

Open <http://127.0.0.1:8894/>. The four completions are fixed fixtures, not model
outputs. Their 50% schema-valid rate demonstrates scoring and is not a benchmark.
The generated JSONL contains fictional invoices and no expected answers.

## Native GRPO recipe

Install the native dependencies in a separate environment; the cookbook has
substantial Torch/Transformers dependencies. The adapter targets
`fireworks-training-cookbook==2026.12.2.1`. Training access and sufficient quota
are required. Obtain supported training and versioned deployment shape resource
names from your Fireworks account; hardware capacity is not assumed here.

```powershell
python -m pip install -r requirements-native.txt
python train_fireworks.py --training-shape accounts/ACCOUNT/trainingShapes/SHAPE --deployment-shape accounts/ACCOUNT/deploymentShapes/SHAPE/versions/VERSION
```

That command validates data and prints a plan without importing the native SDK
or contacting Fireworks. To create billable remote resources, set
`FIREWORKS_API_KEY` in the environment and add `--submit` to the same command.
Never put API keys in source files. The recipe reads local JSONL directly, so
a separate dataset upload and READY polling loop are unnecessary.

The current cookbook uses `TrainerConfig`, a signal-managed `rl_loop.main`, and
top-level `dcp_save_interval`. It no longer accepts the older `InfraConfig`,
`policy_loss`, or nested `weight_sync` arguments. The synchronous recipe performs
GRPO by default and syncs after every optimizer step. The adapter sets
`reset_prompt_cache="all"` and synchronous hotload. It supplies `/no-think` in
the generated training system prompt; training scoring does not strip reasoning.
The recipe handles final checkpoints and cleanup; the final model ID is set by
`--output-model`. Cleanup may scale infrastructure to zero rather than deleting
every resource; inspect the account after an actual run.

## Evaluate actual model outputs

```powershell
python evaluate.py --data artifacts/eval.jsonl --model accounts/ACCOUNT/deployments/DEPLOYMENT --allow-inference
python evaluate.py --data artifacts/eval.jsonl --provider openrouter --model qwen/qwen3-8b --allow-inference --output artifacts/base-eval.json
```

The first command uses `FIREWORKS_API_KEY`; the second uses `OPENROUTER_API_KEY`.
Only normally stopped responses count as completions. Failed requests remain in
the denominator and are recorded by error class without provider error text.
Evaluation can remove a completed leading `<think>...</think>` block. It reports
schema-valid rate and mean reward, never factual extraction accuracy.

## Validation and limits

The local pipeline and tests run on CPU. Native adapter configuration fields and
call contracts were checked against the pinned upstream source. No remote
training, inference, dataset upload, GPU provisioning, or model-weight update was
performed. The full native dependency stack was not installed for the local run.
No reproduction of published model accuracy, latency, cost, or speedup is claimed.
These synthetic prompts replace the reference dataset and are not a production
invoice benchmark. The local demo does not simulate or train a language model.

Upstream references:

- [Structured extraction example](https://github.com/patchy631/ai-engineering-hub/tree/042aeb5067384981eeba6a07fa882f436bb1660d/grpo-finetuning-qwen3)
- [Fireworks cookbook](https://github.com/fw-ai-external/cookbook/tree/8b7e52a2c2cdfb6793b4cc43886c04549b77a336/training)
- [Synchronous RL loop](https://github.com/fw-ai-external/cookbook/blob/8b7e52a2c2cdfb6793b4cc43886c04549b77a336/training/recipes/rl_loop.py)
