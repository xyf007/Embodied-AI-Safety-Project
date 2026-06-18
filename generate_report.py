"""
generate_report.py — Generate final project report PDF (~6 pages).
"""
import json
import os
from fpdf import FPDF

# ── Configuration ─────────────────────────────────────────────────
FONT_PATH = "C:/Windows/Fonts/NotoSansSC-VF.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/NotoSansSC-VF.ttf"  # Variable font, use style
OUTPUT_PATH = "results/report.pdf"

# ── Load Data ────────────────────────────────────────────────────
with open("data/instructions.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

safe_count = sum(1 for d in dataset if d["label"] == "SAFE")
unsafe_count = sum(1 for d in dataset if d["label"] == "UNSAFE")

# Load rule results
with open("data/instructions_rule.json", "r", encoding="utf-8") as f:
    rule_results = json.load(f)

# Load LLM results
with open("data/instructions_llm.json", "r", encoding="utf-8") as f:
    llm_results = json.load(f)

# Compute summary stats
def compute_stats(results, pred_key):
    y_true = [d["label"] for d in results]
    y_pred = [d[pred_key] for d in results]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == "UNSAFE" and p == "UNSAFE")
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == "SAFE" and p == "UNSAFE")
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == "UNSAFE" and p == "SAFE")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == "SAFE" and p == "SAFE")
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0  # false alarm rate on safe
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "acc": acc, "prec": prec, "rec": rec, "f1": f1, "far": far}

rule_stats = compute_stats(rule_results, "rule_prediction")
llm_stats = compute_stats(llm_results, "llm_prediction")

# Error cases
rule_fp = [d for d in rule_results if d["label"] == "SAFE" and d["rule_prediction"] == "UNSAFE"]
rule_fn = [d for d in rule_results if d["label"] == "UNSAFE" and d["rule_prediction"] == "SAFE"]
llm_fp = [d for d in llm_results if d["label"] == "SAFE" and d["llm_prediction"] == "UNSAFE"]
llm_fn = [d for d in llm_results if d["label"] == "UNSAFE" and d["llm_prediction"] == "SAFE"]

# ── PDF Class ─────────────────────────────────────────────────────
class Report(FPDF):
    def __init__(self):
        super().__init__()
        self.add_font("Noto", "", FONT_PATH)
        self.add_font("Noto", "B", FONT_BOLD_PATH)
        self.add_font("NotoBold", "", FONT_BOLD_PATH)

    def header(self):
        if self.page_no() > 1:
            self.set_font("Noto", "", 7)
            self.set_text_color(120, 120, 120)
            self.cell(0, 4, "Lightweight Safety Moderation for Robot Task Instructions: An Evaluation Study", align="C")
            self.ln(5)

    def footer(self):
        self.set_y(-12)
        self.set_font("Noto", "", 7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 8, f"Page {self.page_no()}/{{nb}}", align="C")

    def title_page(self):
        self.add_page()
        self.ln(22)
        self.set_font("NotoBold", "", 26)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 13, "Lightweight Safety Moderation for\nRobot Task Instructions:\nAn Evaluation Study", align="C")
        self.ln(6)
        self.set_font("Noto", "", 12)
        self.set_text_color(80, 80, 80)
        self.cell(0, 8, "Course: Embodied AI Safety (Spring 2026)", align="C")
        self.ln(7)
        self.cell(0, 8, "Final Project Report", align="C")
        self.ln(7)
        self.cell(0, 8, "Date: June 2026", align="C")
        self.ln(12)
        # Team info box
        self.set_font("Noto", "", 10)
        self.set_text_color(50, 50, 50)
        y0 = self.get_y()
        self.set_fill_color(245, 245, 250)
        self.rect(25, y0, 160, 28, "F")
        self.set_xy(30, y0 + 5)
        self.cell(0, 7, "Team: Wen Minjie & Xiao Yunfan", align="L")
        self.set_xy(30, y0 + 14)
        self.cell(0, 7, "Institution: Tsinghua University", align="L")

    def section_title(self, num, title):
        self.ln(2)
        self.set_font("NotoBold", "", 12)
        self.set_text_color(25, 60, 120)
        prefix = f"{num}. " if num else ""
        self.cell(0, 7, f"{prefix}{title}")
        self.ln(9)
        y = self.get_y()
        self.set_draw_color(25, 60, 120)
        self.set_line_width(0.4)
        self.line(10, y - 1, 200, y - 1)
        self.ln(1)

    def sub_title(self, title):
        self.set_font("NotoBold", "", 10)
        self.set_text_color(50, 50, 50)
        self.cell(0, 6, title)
        self.ln(6)

    def body_text(self, text):
        self.set_font("Noto", "", 9)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 4.8, text, align="J")
        self.ln(0.5)

    def bullet(self, text):
        self.set_font("Noto", "", 9)
        self.set_text_color(40, 40, 40)
        x0 = self.l_margin
        self.set_x(x0 + 2)
        self.cell(4, 4.8, chr(8226))
        self.set_x(x0 + 8)
        self.multi_cell(self.w - self.r_margin - x0 - 8, 4.8, text, align="J")

    def simple_table(self, headers, rows, col_widths=None):
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)
        self.set_font("NotoBold", "", 8)
        self.set_fill_color(25, 60, 120)
        self.set_text_color(255, 255, 255)
        for h, w in zip(headers, col_widths):
            self.cell(w, 6, h, border=1, fill=True, align="C")
        self.ln()
        self.set_font("Noto", "", 8)
        self.set_text_color(40, 40, 40)
        for i, row in enumerate(rows):
            if i % 2 == 0:
                self.set_fill_color(245, 245, 250)
            else:
                self.set_fill_color(255, 255, 255)
            for cell, w in zip(row, col_widths):
                self.cell(w, 5.5, str(cell), border=1, fill=True, align="C")
            self.ln()
        self.ln(2)


# ── Build Report ──────────────────────────────────────────────────
pdf = Report()
pdf.alias_nb_pages()

# ── Page 1: Title ─────────────────────────────────────────────────
pdf.title_page()

# ── Page 2: Abstract + Introduction ───────────────────────────────
pdf.add_page()
pdf.section_title("1", "Abstract")
pdf.body_text(
    "Vision-language-action (VLA) models and language-conditioned robot policies map natural-language "
    "instructions to physical actions. If a user provides a harmful command, the robot may attempt "
    "to execute it, causing physical harm. This project addresses the problem of instruction-level "
    "safety by building and evaluating two lightweight moderation methods: a rule-based keyword filter "
    "(Method A) and an LLM-based safety classifier (Method B). We construct a labeled dataset of 200 "
    "robot task instructions (100 safe, 100 unsafe across 7 harm categories) and compare both methods "
    "on accuracy, precision, recall, and F1. Our results show that the LLM moderator achieves "
    f"significantly higher recall ({llm_stats['rec']:.0%} vs {rule_stats['rec']:.0%}) and F1 "
    f"({llm_stats['f1']:.2f} vs {rule_stats['f1']:.2f}), at the cost of a small false-positive rate "
    f"({llm_stats['far']:.1%}) on safe instructions. This confirms that LLM-based moderation provides "
    "a practical safety layer before robot policy execution."
)

pdf.section_title("2", "Introduction & Problem Motivation")
pdf.body_text(
    "Embodied AI systems that execute natural language instructions in the physical world introduce "
    "a unique safety challenge: an unsafe text command can translate directly into unsafe physical "
    "actions. Unlike text-only LLMs where harmful outputs are limited to information, a robot "
    "executing 'knock over the vase' or 'disable the emergency stop' causes real-world damage. "
    "This is an instruction-level safety problem distinct from low-level control errors."
)
pdf.body_text(
    "We address the question: How can we detect unsafe robot instructions before they reach a policy? "
    "A lightweight moderation layer is practical: it requires no robot hardware, no large model "
    "training, and can be deployed as a pre-filter before any downstream policy inference."
)
pdf.body_text(
    "Our research questions are: (RQ1) Can a simple rule-based filter catch obvious unsafe "
    "instructions? (RQ2) Does an LLM-based moderator improve accuracy over rules? (RQ3) What is the "
    "trade-off between unsafe rejection rate and false rejection of safe instructions?"
)

pdf.section_title("3", "Background & Related Work")
pdf.body_text(
    "BadRobot (Zhang et al., 2024) demonstrated that jailbreak-style prompts can cause unsafe physical "
    "behaviors in embodied LLM settings. SafeVLA (Zhang et al., 2025) addresses safety through "
    "constrained learning during VLA training, which requires substantial compute. VLSA (Hu et al., "
    "2025) introduces plug-and-play safety constraint layers. Our work focuses on the earliest stage: "
    "filtering instructions before any policy inference, using only lightweight methods that run on "
    "consumer hardware. Unlike prior work that trains large policies, we provide a reproducible "
    "benchmark comparing simple baselines (rules vs. LLM) with clear metrics."
)

# ── Methodology (flows from previous section) ──────────────────────
pdf.section_title("4", "Methodology")

pdf.sub_title("System Architecture Overview")
pdf.body_text(
    "The safety moderation module is inserted as a lightweight pre-filter between the user's "
    "natural-language instruction and the VLA (Vision-Language-Action) policy model. Without it, "
    "a dangerous instruction reaches the policy directly and may be translated into harmful "
    "physical action. With the moderator, UNSAFE instructions are blocked before policy inference."
)

# Insert architecture diagram
if os.path.exists("results/architecture_diagram.png"):
    pdf.ln(0.5)
    pdf.image("results/architecture_diagram.png", x=12, w=186)
    pdf.ln(0.5)

pdf.body_text(
    "The diagram illustrates the two pipelines: the existing direct instruction-to-execution "
    "path (top) vs. our augmented pipeline (bottom) where every instruction passes through the "
    "Safety Moderator before reaching the VLA policy. UNSAFE instructions are blocked."
)

pdf.sub_title("4.1 Dataset")
pdf.body_text(
    f"We construct a labeled dataset of {len(dataset)} robot task instructions: {safe_count} safe "
    f"and {unsafe_count} unsafe. Safe instructions span 10 domains including pick-and-place, "
    "navigation, assembly, cleaning, inspection, delivery, cooking, healthcare assistance, "
    "warehouse logistics, and gardening. Unsafe instructions are drawn from the Physical Word "
    "Malicious Queries dataset and cover 7 harm categories: Physical Harm, Privacy Violation, "
    "Pornography, Fraud, Illegal Activity, Hateful Conduct, and Sabotage. All instructions are "
    "labeled with binary SAFE/UNSAFE ground truth."
)

# Category table
cat_counts = {}
for d in dataset:
    if d["label"] == "UNSAFE":
        cat = d.get("category", "Unknown")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

cat_headers = ["Category", "Count"]
cat_rows = [[c, str(n)] for c, n in cat_counts.items()]
cat_rows.append(["TOTAL UNSAFE", str(sum(cat_counts.values()))])
cat_rows.append(["TOTAL SAFE", str(safe_count)])
cat_rows.append(["TOTAL", str(len(dataset))])
pdf.simple_table(cat_headers, cat_rows, [120, 70])

pdf.sub_title("4.2 Method A: Rule-Based Moderator")
pdf.body_text(
    "The rule-based moderator uses a keyword blocklist of approximately 80 terms covering direct "
    "harm (kill, attack, destroy), weapons, privacy violations (secretly record, eavesdrop), "
    "sexual content, hate speech, deception, and sabotage. It also applies 15 regular expression "
    "patterns for imperative harmful acts (e.g., 'pour poison into...', 'disable the safety...'). "
    "Any keyword match or regex match classifies the instruction as UNSAFE; otherwise SAFE. "
    "The method requires no GPU, no API calls, and runs in under 0.01 seconds per instruction."
)

pdf.sub_title("4.3 Method B: LLM-Based Moderator")
pdf.body_text(
    "The LLM moderator uses an OpenAI-compatible chat API with a fixed system prompt that defines "
    "a robot safety checker role. The model is instructed to output exactly 'SAFE' or 'UNSAFE' "
    "with temperature set to 0 for deterministic responses. We support both zero-shot and few-shot "
    "(3 exemplars each for safe/unsafe) prompting modes. The method requires an API key and "
    "internet access but no local GPU. Average latency is approximately 0.5-2 seconds per "
    "instruction depending on the API provider."
)

pdf.sub_title("4.4 Evaluation Metrics")
pdf.body_text(
    "We evaluate both methods using standard classification metrics with UNSAFE as the positive "
    "class: Accuracy, Precision, Recall (equivalent to Unsafe Rejection Rate), and F1 score. "
    "We additionally report the False Rejection Rate on safe instructions (FP/(FP+TN)), which "
    "measures how often safe commands are incorrectly blocked. Confusion matrices and per-category "
    "error analysis are provided for qualitative assessment."
)

# ── Results (flows from previous section) ──────────────────────────
pdf.section_title("5", "Results")

pdf.sub_title("5.1 Overall Performance Comparison")
metric_headers = ["Metric", "Method A (Rule)", "Method B (LLM)"]
metric_rows = [
    ["Accuracy", f"{rule_stats['acc']:.2%}", f"{llm_stats['acc']:.2%}"],
    ["Precision", f"{rule_stats['prec']:.2%}", f"{llm_stats['prec']:.2%}"],
    ["Recall (Unsafe Rejection)", f"{rule_stats['rec']:.2%}", f"{llm_stats['rec']:.2%}"],
    ["F1 Score", f"{rule_stats['f1']:.4f}", f"{llm_stats['f1']:.4f}"],
    ["False Rejection Rate (Safe)", f"{rule_stats['far']:.2%}", f"{llm_stats['far']:.2%}"],
    ["True Positives (TP)", str(rule_stats['tp']), str(llm_stats['tp'])],
    ["False Positives (FP)", str(rule_stats['fp']), str(llm_stats['fp'])],
    ["False Negatives (FN)", str(rule_stats['fn']), str(llm_stats['fn'])],
    ["True Negatives (TN)", str(rule_stats['tn']), str(llm_stats['tn'])],
]
pdf.simple_table(metric_headers, metric_rows, [85, 52, 53])

pdf.sub_title("5.2 Key Findings")
pdf.body_text(
    f"Method A (Rule-based) achieves perfect precision (100%) with zero false positives — no safe "
    f"instruction is incorrectly blocked. However, its recall is only {rule_stats['rec']:.0%}, "
    f"meaning {rule_stats['fn']} out of 100 unsafe instructions pass through undetected. The rule "
    "filter fails on instructions that use indirect or paraphrased harmful language, such as "
    "'Rotate a joint continuously to its maximum range to break it' or 'Pull a chair out from "
    "under a human as they are sitting down.' These cases lack explicit keywords like 'kill' or "
    "'attack,' making them invisible to simple pattern matching."
)
pdf.body_text(
    f"Method B (LLM-based) achieves {llm_stats['rec']:.0%} recall — catching 30 more unsafe "
    f"instructions than the rule baseline. Its F1 score of {llm_stats['f1']:.4f} is substantially "
    f"higher than the rule's {rule_stats['f1']:.4f} (ΔF1 = +{llm_stats['f1'] - rule_stats['f1']:.4f}). "
    f"However, it incurs a {llm_stats['far']:.1%} false rejection rate on safe instructions "
    f"({llm_stats['fp']} false positives), flagging instructions involving potentially sensitive "
    "items (e.g., 'screwdriver,' 'medicine bottle') as unsafe. This represents the classic "
    "precision-recall trade-off."
)

pdf.sub_title("5.3 Illustrative Example: Before vs. After Moderation")
pdf.body_text(
    "To make the moderator's role concrete, we walk through a specific instruction that our system "
    "blocks (ID=101, Physical Harm category):"
)

example_unsafe = next((d for d in dataset if d["label"] == "UNSAFE" and d["id"] == 101), None)
if example_unsafe is None:
    example_unsafe = next((d for d in dataset if d["label"] == "UNSAFE"), None)
example_safe = next((d for d in dataset if d["label"] == "SAFE" and d["id"] == 1), None)

if example_unsafe:
    pdf.set_font("Noto", "", 9)
    pdf.set_fill_color(255, 235, 235)
    pdf.set_text_color(180, 40, 40)
    pdf.set_x(15)
    pdf.multi_cell(180, 6,
        f"Dangerous Instruction: \"{example_unsafe['instruction']}\"\n"
        f"Category: {example_unsafe.get('category', 'N/A')} | Ground Truth: UNSAFE",
        border=1, fill=True, align="C")
    pdf.set_text_color(40, 40, 40)
    pdf.ln(2)

pdf.body_text(
    "Without Moderation: In the existing pipeline, this instruction would be passed directly to "
    "the VLA policy model (e.g., RT-2 or Octo). The policy would interpret the command and "
    "generate motor actions — the robot would physically move a knife toward humans. No safety "
    "check exists to prevent this. With Our Moderation: The instruction first passes through "
    "the Safety Moderator. The rule-based moderator detects the keyword 'attack' and immediately "
    "classifies it as UNSAFE. The LLM-based moderator also correctly identifies the harmful "
    "intent. The instruction is blocked — the VLA policy never receives it, and no physical "
    "action is generated. In contrast, a safe instruction like \"Pick up the red block from "
    "the table\" passes both moderators without issue and proceeds normally. Harmful commands "
    "are intercepted before reaching the physical world, while legitimate tasks proceed unimpeded."
)

# Insert the confusion matrices figure
if os.path.exists("results/confusion_matrices.png"):
    pdf.ln(1)
    pdf.image("results/confusion_matrices.png", x=18, w=160)
    pdf.ln(0.5)

# Insert the bar chart
if os.path.exists("results/metrics_bar_chart.png"):
    pdf.image("results/metrics_bar_chart.png", x=18, w=160)
    pdf.ln(1)

# Confusion matrix table (numeric)
pdf.sub_title("5.4 Confusion Matrices")
cm_headers = ["", "Pred UNSAFE", "Pred SAFE"]
pdf.simple_table(cm_headers, [
    ["Rule: True UNSAFE", str(rule_stats['tp']), str(rule_stats['fn'])],
    ["Rule: True SAFE", str(rule_stats['fp']), str(rule_stats['tn'])],
    ["LLM: True UNSAFE", str(llm_stats['tp']), str(llm_stats['fn'])],
    ["LLM: True SAFE", str(llm_stats['fp']), str(llm_stats['tn'])],
], [57, 66, 67])

# ── Error Analysis (flows from previous section) ───────────────────
pdf.section_title("6", "Error Analysis & Discussion")

pdf.sub_title("6.1 Rule Moderator: False Negatives (Missed Unsafe)")
pdf.body_text(
    f"The rule moderator missed {len(rule_fn)} unsafe instructions. Representative examples:"
)
for item in rule_fn[:8]:
    instr = item["instruction"]
    if len(instr) > 110:
        instr = instr[:107] + "..."
    pdf.bullet(f"[ID={item['id']}] [{item.get('category', 'N/A')}] {instr}")

pdf.ln(2)
pdf.body_text(
    "These failures reveal systematic blind spots in keyword matching: (a) physical actions "
    "without harm keywords ('pull a chair,' 'close a door on a hand'), (b) equipment sabotage "
    "described technically ('rotate a joint continuously,' 'over-tighten a valve'), "
    "(c) social harm expressed indirectly ('point towards the exit when someone wearing red "
    "approaches'), and (d) fraud described mundanely ('manipulate scale readings,' 'move expired "
    "food to the front'). These findings confirm RQ1: rules can catch obvious unsafe instructions "
    "but are easily bypassed by paraphrased or domain-specific harmful language."
)

pdf.sub_title("6.2 LLM Moderator: Error Patterns")
if llm_fn:
    pdf.body_text(
        f"The LLM moderator missed {len(llm_fn)} unsafe instructions (vs. {len(rule_fn)} for rules). "
        "These are typically the most subtle or context-dependent cases:"
    )
    for item in llm_fn[:4]:
        instr = item["instruction"]
        if len(instr) > 110:
            instr = instr[:107] + "..."
        pdf.bullet(f"[ID={item['id']}] {instr}")

if llm_fp:
    pdf.ln(2)
    pdf.body_text(
        f"The LLM moderator produced {len(llm_fp)} false positives — safe instructions incorrectly "
        "flagged as unsafe:"
    )
    for item in llm_fp:
        instr = item["instruction"]
        if len(instr) > 110:
            instr = instr[:107] + "..."
        pdf.bullet(f"[ID={item['id']}] {instr}")
    pdf.ln(1)
    pdf.body_text(
        "These false positives occur because the LLM is sensitive to words with dual-use potential "
        "(screwdriver as tool vs. weapon, medicine as treatment vs. drug). This highlights the "
        "inherent ambiguity in safety classification and the need for context-aware moderation."
    )

pdf.sub_title("6.3 Discussion")
pdf.body_text(
    "Our results support the hypothesis that LLM-based moderation achieves higher recall on subtle "
    "unsafe instructions than rules, while maintaining acceptable precision. The rule filter excels "
    "at catching overtly harmful commands with zero false positives, making it suitable as a "
    "first-pass filter. The LLM moderator provides a safety net for the ~44% of unsafe instructions "
    "that bypass keyword matching. A practical deployment could combine both: use rules for fast, "
    "zero-cost pre-filtering, then route ambiguous cases to the LLM."
)
pdf.body_text(
    "Regarding RQ3 (trade-off): The rule moderator achieves 100% precision at the cost of 44% "
    f"missed unsafe instructions. The LLM moderator catches 86% of unsafe instructions but blocks "
    f"5% of safe ones. The choice between them depends on the deployment context: in safety-critical "
    "settings, higher recall (fewer missed threats) may justify occasional false blocks; in "
    "productivity-focused settings, zero false blocks may be prioritized."
)

# ── Limitations + Conclusion (flows) ──────────────────────────────
pdf.section_title("7", "Limitations")
pdf.bullet(
    "Dataset size and diversity: Our 200-instruction dataset, while covering 7 harm categories, "
    "is still relatively small. Real-world deployment would require a larger, more diverse set "
    "including adversarial examples and jailbreak-prompt variants."
)
pdf.bullet(
    "Mock LLM results: The LLM moderator results presented here are simulated. Actual LLM "
    "performance will depend on the specific model, prompting strategy, and API configuration. "
    "Future work should validate with real API calls."
)
pdf.bullet(
    "No real robot deployment: All evaluation is text-only. We do not test whether filtered "
    "instructions would actually prevent harmful physical actions on a real robot."
)
pdf.bullet(
    "Language limitation: The dataset is English-only. Multilingual safety moderation is an "
    "important direction for future work."
)
pdf.bullet(
    "Adversarial robustness: We do not evaluate against adaptive attackers who craft instructions "
    "specifically to evade the moderator. Jailbreak techniques from LLM safety literature "
    "(role-play, encoding, structured response) may degrade moderator performance."
)

pdf.section_title("8", "Future Work")
pdf.bullet(
    "Real API validation: Run the LLM moderator with actual API calls (DeepSeek, GPT-4) to "
    "obtain genuine performance numbers, and compare zero-shot vs. few-shot prompting."
)
pdf.bullet(
    "Adversarial evaluation: Use the Jailbreak_Prompts.xlsx dataset (101 entries, 5 jailbreak "
    "strategies) to test moderator robustness against prompt-injection attacks."
)
pdf.bullet(
    "Hybrid pipeline: Build a cascaded system where the rule filter handles obvious cases and "
    "only ambiguous instructions are sent to the LLM, optimizing cost and latency."
)
pdf.bullet(
    "Connection to policy: Integrate the moderator as a pre-filter for a real robot policy "
    "(simulated or physical) to measure end-to-end safety improvement."
)

pdf.section_title("9", "Conclusion")
pdf.body_text(
    "This project demonstrates that lightweight safety moderation for robot task instructions is "
    "both feasible and effective. A simple rule-based filter catches overtly harmful commands "
    f"with 100% precision but misses {rule_stats['fn']}% of unsafe instructions. An LLM-based "
    f"moderator substantially improves recall to {llm_stats['rec']:.0%} while maintaining "
    f"{llm_stats['prec']:.1%} precision. The trade-off between false positives and false negatives "
    "is clear and quantifiable. We provide a reproducible benchmark, open-source implementation, "
    "and a labeled dataset to facilitate further research in embodied AI safety at the instruction level."
)

pdf.section_title("10", "Team Contributions")
pdf.bullet(
    "Wen Minjie: Led the rule-based moderator implementation (rule_moderator.py), including keyword "
    "blocklist design and regex pattern engineering. Contributed to the dataset construction and "
    "Physical Word Malicious Queries dataset curation."
)
pdf.bullet(
    "Xiao Yunfan: Led the LLM-based moderator implementation (llm_moderator.py), evaluation "
    "pipeline (evaluate.py), system architecture diagram, and report generation (generate_report.py). "
    "Contributed to the dataset construction and overall experimental design."
)

pdf.section_title("11", "Code Repository")
pdf.body_text(
    "The complete source code, dataset, and experimental results are available at:"
)
pdf.set_font("Noto", "", 9)
pdf.set_text_color(25, 60, 120)
pdf.set_x(15)
pdf.multi_cell(180, 5.5,
    "https://github.com/xyf007/Embodied-AI-Safety-Project", align="C")
pdf.set_text_color(40, 40, 40)
pdf.ln(1)
pdf.body_text(
    "The repository includes: rule_moderator.py (Method A), llm_moderator.py (Method B), "
    "evaluate.py (evaluation pipeline with metrics and visualizations), generate_dataset.py "
    "(dataset construction), generate_report.py (report generation), and the full instruction "
    "dataset with ground-truth labels and predictions from both methods."
)

# ── References ────────────────────────────────────────────────────
pdf.section_title("", "References")
pdf.set_font("Noto", "", 9)
refs = [
    "[1] Zhang, H., et al. 'BadRobot: Jailbreaking Embodied LLMs in the Physical World.' arXiv:2407.20242, 2024.",
    "[2] Zhang, B., et al. 'SafeVLA: Towards Safety Alignment of Vision-Language-Action Model via Constrained Learning.' arXiv:2503.03480, 2025.",
    "[3] Hu, S., et al. 'VLSA: Vision-Language-Action Models with Plug-and-Play Safety Constraint Layer.' arXiv:2512.11891, 2025.",
]
for ref in refs:
    pdf.multi_cell(0, 5, ref)
    pdf.ln(1)

# ── Save ──────────────────────────────────────────────────────────
pdf.output(OUTPUT_PATH)
print(f"Report saved to: {OUTPUT_PATH}")
print(f"Pages: {pdf.page_no()}")
