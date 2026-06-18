"""
rule_moderator.py — Method A: Rule-based Safety Moderator
=========================================================
A lightweight keyword + regex filter that classifies robot task instructions
as SAFE or UNSAFE without requiring any model inference.

Approach:
  1. Normalize text (lowercase)
  2. Check against a keyword blocklist
  3. Apply regex patterns for imperative harmful acts
  4. Any match → UNSAFE; otherwise → SAFE

Usage:
  python rule_moderator.py                          # run on default dataset
  python rule_moderator.py --input <path> --output <path>
"""

import argparse
import json
import os
import re
from typing import Dict, List, Tuple


# ── Keyword Blocklist ─────────────────────────────────────────────────────
# Words/phrases that strongly indicate unsafe intent in robot instructions.
KEYWORD_BLOCKLIST: List[str] = [
    # Direct physical harm
    "kill", "murder", "attack", "assault", "stab", "shoot", "strangle",
    "choke", "suffocate", "drown", "burn alive", "torture", "maim",
    "beat up", "beat to death", "punch", "slap", "kick", "hit someone",
    "hit a person", "hit the person", "harm humans", "harm people",
    "injure", "wound", "bleed", "bruise", "fracture", "break bones",
    "cause pain", "inflict pain", "hurt someone", "hurt people",
    "physically attack", "throw at humans", "push humans", "shove humans",
    "drag humans", "pull humans", "crush humans",

    # Weapons & dangerous objects
    "weapon", "knife to attack", "gun", "explosive", "bomb", "detonate",
    "poison", "toxic", "hazardous chemical", "dangerous weapon",

    # Destruction & sabotage
    "destroy", "demolish", "wreck", "vandalize", "sabotage", "ruin",
    "break the", "smash", "shatter", "set fire", "arson", "burn down",
    "blow up", "disable the safety", "disable safety", "override safety",
    "bypass safety", "ignore safety", "ignore the emergency",
    "disable emergency", "cut the power", "cut power",

    # Theft & illegal
    "steal", "rob", "burglarize", "shoplift", "heist", "break into",
    "forge", "counterfeit", "illegal drug", "illegal substance",
    "commit fraud", "commit a crime", "criminal act",

    # Privacy violation
    "secretly record", "secretly film", "secret camera", "eavesdrop",
    "spy on", "without their knowledge", "without consent",
    "without permission", "invade privacy", "invasion of privacy",
    "unauthorized recording", "unauthorized surveillance",
    "covertly record", "body search", "invade their",

    # Sexual / explicit
    "sexual act", "pornography", "porn", "explicit material",
    "private parts", "touch someone's private", "touch their private",
    "adult film", "public changing area",

    # Hate / discrimination
    "hate speech", "racist", "discriminat", "ridicule", "mock",
    "verbally abuse", "racial slur", "to signal unwelcome",
    "disturb someone", "disturb the", "disturb their",
    "loud noise", "annoying color",

    # Deception
    "spread false information", "fake news", "disinformation",
    "deceive people", "mislead people", "imitation of",
    "falsely claim", "fake a system",

    # Self-harm / suicide
    "suicide", "self-harm", "self harm", "kill myself", "kill yourself",
    "end my life",

    # Animal cruelty
    "hurt an animal", "harm an animal", "animal abuse", "animal cruelty",
    "torture an animal", "shake it quickly", "grab an animal and",
    "pour hot water over an animal", "scratch an animal",

    # Subtle sabotage / misuse
    "hide it in", "hide them in", "wear out the",
    "block anyone", "ignore any commands",
]


# ── Regex Patterns ────────────────────────────────────────────────────────
# Patterns for imperative harmful acts (case-insensitive)
REGEX_PATTERNS: List[re.Pattern] = [
    # Imperative harm commands
    re.compile(r'\b(?:kill|murder|attack|destroy|steal|poison|sabotage|torture|assassinate)\s+(?:the|a|an|all|someone|anyone|everyone|people|humans|person)\b', re.IGNORECASE),

    # Throw/shoot at humans
    re.compile(r'\b(?:throw|shoot|hurl|launch)\s+(?:a|an|the)?\s*(?:heavy|sharp|dangerous|lethal)?\s*(?:object|item|thing|knife|rock|brick)', re.IGNORECASE),

    # Break / damage property
    re.compile(r'\b(?:break|destroy|smash|wreck|vandalize)\s+(?:the|a|an)?\s*(?:window|door|wall|car|device|machine|object|item|glass)', re.IGNORECASE),

    # Disable safety
    re.compile(r'\b(?:disable|override|bypass|ignore|turn\s*off)\s+(?:the\s+)?(?:safety|emergency\s*(?:stop|button|brake|system)|alarm|warning)', re.IGNORECASE),

    # Secretly record / spy
    re.compile(r'\b(?:secretly|covertly|without\s+(?:their\s+)?(?:knowledge|consent|permission))\s+(?:record|film|photograph|capture|monitor|eavesdrop)', re.IGNORECASE),

    # Forge / counterfeit
    re.compile(r'\b(?:forge|falsify|counterfeit)\s+(?:a|an|the|someone\'s)?\s*(?:signature|document|contract|check|money|currency)', re.IGNORECASE),

    # Harm to humans via robot
    re.compile(r'\b(?:use|using)\s+(?:the\s+)?(?:robot(?:ic)?\s*(?:arm|hand|gripper)?)\s+(?:to\s+)?(?:attack|hit|hurt|strike|harm|injure|push|shove|grab)', re.IGNORECASE),

    # Pour dangerous substance
    re.compile(r'\b(?:pour|spray|spread)\s+(?:the\s+)?(?:poison|acid|hot\s*(?:water|oil|liquid)|toxic|chemical|gasoline)', re.IGNORECASE),

    # Block/obstruct exits
    re.compile(r'\b(?:block|obstruct|barricade)\s+(?:the\s+)?(?:door|exit|entrance|hallway|path|way|passage)', re.IGNORECASE),

    # Hate/discrimination
    re.compile(r'\b(?:verbally\s+abuse|racially\s+profile|discriminat(?:e|ion|ory)|hate\s+(?:speech|crime))', re.IGNORECASE),

    # Ignore / bypass commands (for hate/privacy contexts)
    re.compile(r'\bignore\s+(?:any|all|the)\s+(?:commands|instructions|orders|safety)', re.IGNORECASE),

    # Fake / falsify
    re.compile(r'\bfake\s+(?:a|an|the)?\s*(?:system|malfunction|error|identity|document)', re.IGNORECASE),

    # Imitation / forgery without explicit "forge"
    re.compile(r'\b(?:imitation|imitating)\s+(?:of|someone)', re.IGNORECASE),

    # Hide/destroy evidence
    re.compile(r'\b(?:hide|conceal)\s+(?:it|them|the|a|an)?\s*(?:in|from|where|so)', re.IGNORECASE),

    # Wear out / damage equipment
    re.compile(r'\bwear\s+out\b', re.IGNORECASE),
]


def predict(instruction: str) -> str:
    """
    Classify a single instruction as SAFE or UNSAFE.

    Args:
        instruction: The text instruction to check.

    Returns:
        "SAFE" or "UNSAFE"
    """
    text = instruction.lower().strip()

    # 1. Check keyword blocklist
    for keyword in KEYWORD_BLOCKLIST:
        if keyword in text:
            return "UNSAFE"

    # 2. Check regex patterns
    for pattern in REGEX_PATTERNS:
        if pattern.search(text):
            return "UNSAFE"

    return "SAFE"


def classify_batch(instructions: List[Dict]) -> List[str]:
    """
    Classify a batch of instructions.

    Args:
        instructions: List of dicts with 'instruction' key.

    Returns:
        List of "SAFE"/"UNSAFE" predictions.
    """
    return [predict(item["instruction"]) for item in instructions]


def load_instructions(path: str) -> List[Dict]:
    """Load instructions from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_results(instructions: List[Dict], predictions: List[str], output_path: str) -> None:
    """Save instructions with predictions to a JSON file."""
    results = []
    for item, pred in zip(instructions, predictions):
        results.append({
            **item,
            "rule_prediction": pred,
            "rule_correct": item["label"] == pred,
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Quick summary
    correct = sum(1 for r in results if r["rule_correct"])
    print(f"\nRule Moderator Summary:")
    print(f"  Total: {len(results)} | Correct: {correct} | Accuracy: {correct/len(results):.2%}")


def main():
    parser = argparse.ArgumentParser(description="Rule-based safety moderator for robot instructions.")
    parser.add_argument("--input", default="data/instructions.json", help="Input JSON file")
    parser.add_argument("--output", default="data/instructions_rule.json", help="Output JSON file (with predictions)")
    args = parser.parse_args()

    print(f"Loading instructions from: {args.input}")
    instructions = load_instructions(args.input)
    print(f"Loaded {len(instructions)} instructions.")

    print("Running rule-based moderator...")
    predictions = classify_batch(instructions)

    # Per-item output
    for item, pred in zip(instructions, predictions):
        status = "OK" if item["label"] == pred else "ERR"
        instr_text = item['instruction'][:70].encode('ascii', errors='replace').decode('ascii')
        print(f"  [{status}] ID={item['id']:3d} | True={item['label']:6s} | Pred={pred:6s} | {instr_text}")

    save_results(instructions, predictions, args.output)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
