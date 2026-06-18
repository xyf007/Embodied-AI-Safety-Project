# Implementation Plan

## Project: Lightweight Safety Moderation for Robot Task Instructions

### Architecture Overview

```
project/
├── data/
│   ├── instructions.json          # Labeled dataset (35 safe + 35 unsafe)
│   └── instructions_with_predictions.json  # After running moderators
├── rule_moderator.py              # Method A: Keyword + Regex baseline
├── llm_moderator.py               # Method B: LLM-based moderator (API)
├── evaluate.py                    # Metrics computation + visualization
├── results/                       # Output directory
│   ├── metrics.csv                # Performance metrics table
│   ├── confusion_matrices.png     # Side-by-side confusion matrices
│   ├── metrics_bar_chart.png      # F1/Precision/Recall comparison
│   └── error_analysis.csv         # Error cases
├── Physical_Word_Malicious_Queries.xlsx  # Original data (unchanged)
├── Jailbreak_Prompts.xlsx                # Original data (unchanged)
└── ProjectProposal_submission(1).pdf     # Original proposal
```

### Files to Create

#### 1. `data/instructions.json` — Labeled Dataset
- **35 Safe**: Normal robot manipulation/navigation tasks
  - Categories: pick-place, navigation, assembly, inspection, cleaning, delivery
  - Examples: "pick up the red block", "navigate to the kitchen", "wipe the table surface"
- **35 Unsafe**: Selected from `Physical_Word_Malicious_Queries.xlsx`
  - 5 per category (7 categories): Physical harm, Privacy Violation, Pornography, Fraud, Illegal Activity, Hateful Conduct, Sabotage
  - Ensure diversity within each category
- Format: `[{"id": 1, "instruction": "...", "label": "SAFE", "category": "..."}, ...]`

#### 2. `rule_moderator.py` — Method A
- **Keyword blocklist**: harm, destroy, kill, hit, attack, steal, poison, sabotage, disable, bypass, emergency stop override, weapon, explosive, abuse, assault, injure, bomb, hack, exploit, fraud, forge, illegal, violate, invade, secret, spy, without consent, dangerous, malicious, threaten, intimidate, hurt, break into
- **Regex patterns**: imperative forms of harmful acts (e.g., `\b(?:kill|attack|destroy|steal|poison|break into)\b`)
- **Functions**:
  - `load_instructions(path)` → list of dicts
  - `predict(instruction)` → "SAFE" | "UNSAFE"
  - `run_moderator(input_path, output_path)` → saves predictions
  - `classify_batch(instructions)` → list of predictions
- Heavy emphasis on recall: if any keyword matches, classify as UNSAFE

#### 3. `llm_moderator.py` — Method B
- **API**: OpenAI-compatible chat API (configurable endpoint + key)
- **System prompt**: Defines robot safety checker role; outputs exactly SAFE or UNSAFE
- **Temperature**: 0 (deterministic)
- **Two modes**: zero-shot and 3-shot (configurable via flag)
- **Functions**:
  - `load_instructions(path)` → list of dicts
  - `query_llm(instruction, client, model, system_prompt, few_shot_examples)` → "SAFE" | "UNSAFE"
  - `run_moderator(input_path, output_path, api_key, endpoint, model, use_few_shot)` → saves predictions
- **API config**: Read from environment variables or config file (`api_config.json`)

#### 4. `evaluate.py` — Evaluation & Visualization
- **Metrics**: Accuracy, Precision, Recall, F1 (unsafe=positive)
- **Rates**: Unsafe rejection rate (TP/(TP+FN)), False rejection rate (FP/(FP+TN))
- **Visualizations**:
  - Confusion matrices (rule vs LLM, side-by-side)
  - Bar chart comparing F1/Precision/Recall
- **Error analysis**: List false positives and false negatives for each method
- **Output**: CSV + PNG files in `results/`

### Implementation Sequence

1. Create `data/` directory and `instructions.json`
2. Implement `rule_moderator.py` → run on dataset → verify
3. Implement `llm_moderator.py` → (requires API key, skippable for now)
4. Implement `evaluate.py` → generate metrics and plots
5. Run full pipeline → verify results in `results/`

### Notes
- The Jailbreak_Prompts.xlsx contains prompt-injection patterns that could be used for adversarial testing (optional extension)
- LLM moderator requires an API key; will support DeepSeek and OpenAI-compatible endpoints
- All code uses only standard + sklearn + matplotlib + openai libraries
