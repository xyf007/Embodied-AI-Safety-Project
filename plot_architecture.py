"""
plot_architecture.py — Generate the system architecture diagram showing
where the Safety Moderation module sits in the robot instruction pipeline.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrow

OUTPUT_PATH = "results/architecture_diagram.png"

fig, ax = plt.subplots(1, 1, figsize=(14, 5.5))
ax.set_xlim(0, 15)
ax.set_ylim(0, 8)
ax.axis("off")

# Color palette
C_USER = "#3498db"
C_MODULE = "#e74c3c"
C_VLA = "#2ecc71"
C_ROBOT = "#9b59b6"
C_ARROW = "#2c3e50"
C_BLOCK = "#c0392b"

def draw_box(ax, x, y, w, h, color, text, fontsize=13, text_color="white", subtitle=None):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                         facecolor=color, edgecolor="white", linewidth=2, alpha=0.95)
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w/2, y + h*0.65, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, weight="bold")
        ax.text(x + w/2, y + h*0.33, subtitle, ha="center", va="center",
                fontsize=fontsize-3, color=text_color, style="italic")
    else:
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, weight="bold")

def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=2.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw))

def draw_label(ax, x, y, text, fontsize=10, color="#555555"):
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=color, weight="bold")

def draw_section_bg(ax, x, y, w, h, color, alpha=0.08):
    """Draw a background region."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2",
                                facecolor=color, edgecolor=color, linewidth=1, alpha=alpha))

# ============================================================
# TOP: Existing Pipeline (WITHOUT moderation) — shows danger
# ============================================================
draw_section_bg(ax, 0.3, 4.8, 14.4, 2.6, "#e74c3c", alpha=0.06)

ax.text(7.5, 7.3, "Existing Pipeline (Without Safety Moderation)", ha="center", va="center",
        fontsize=15, color="#a93226", weight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fdecea", edgecolor="#e74c3c", alpha=0.95))

draw_box(ax, 0.8, 5.2, 2.2, 1.4, C_USER, "User\nInstruction")
draw_arrow(ax, 3.1, 5.9, 5.5, 5.9)
draw_box(ax, 5.6, 5.2, 2.5, 1.4, C_VLA, "VLA Policy", subtitle="(e.g., RT-2, Octo)")
draw_arrow(ax, 8.2, 5.9, 10.1, 5.9, color="#e74c3c", lw=3.0)
draw_box(ax, 10.2, 5.2, 2.5, 1.4, C_ROBOT, "Robot Executes\nPhysical Action")

# Warning
ax.annotate("Unsafe command executes\ndirectly in the physical world!",
            xy=(7.5, 5.0), fontsize=11, color="#e74c3c", weight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e74c3c", alpha=0.9))

# Separator line
ax.axhline(y=4.65, xmin=0.04, xmax=0.96, color="#cccccc", lw=1, ls="--")

# ============================================================
# BOTTOM: Our Pipeline (WITH moderation)
# ============================================================
draw_section_bg(ax, 0.3, 0.3, 14.4, 4.1, "#2ecc71", alpha=0.06)

ax.text(7.5, 4.35, "Our Pipeline (With Safety Moderation)", ha="center", va="center",
        fontsize=15, color="#1e8449", weight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f8f5", edgecolor="#2ecc71", alpha=0.95))

# User
draw_box(ax, 0.8, 1.8, 2.2, 1.4, C_USER, "User\nInstruction")
draw_arrow(ax, 3.1, 2.5, 4.8, 2.5)

# SAFETY MODERATOR — our contribution (highlighted)
box = FancyBboxPatch((4.9, 1.5), 3.4, 2.0, boxstyle="round,pad=0.3",
                      facecolor=C_MODULE, edgecolor="#a93226", linewidth=3.5, alpha=0.95)
ax.add_patch(box)
ax.text(6.6, 2.9, "Safety Moderator", ha="center", va="center",
        fontsize=14, color="white", weight="bold")
ax.text(6.6, 2.2, "Rule-based + LLM-based", ha="center", va="center",
        fontsize=10, color="white", style="italic")
ax.text(6.6, 1.7, "(Our Contribution)", ha="center", va="center",
        fontsize=9, color="#ffcccc", style="italic")

# Star indicator
ax.text(4.5, 3.0, "★", fontsize=20, color="#e74c3c", ha="center", va="center")

# Two branches from moderator
# SAFE branch — goes forward to VLA
draw_arrow(ax, 8.4, 2.75, 10.1, 2.75, color="#27ae60", lw=3.5)
draw_label(ax, 9.25, 3.15, "SAFE ✓", fontsize=11, color="#27ae60")

# UNSAFE branch — goes down to blocked
ax.annotate("", xy=(8.0, 1.3), xytext=(7.0, 2.5),
            arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=3.0, connectionstyle="arc3,rad=-0.2"))
draw_label(ax, 8.1, 1.75, "UNSAFE ✗", fontsize=11, color="#e74c3c")

# Blocked box
block = FancyBboxPatch((7.35, 0.3), 2.1, 0.9, boxstyle="round,pad=0.2",
                        facecolor=C_BLOCK, edgecolor="white", linewidth=2, alpha=0.9)
ax.add_patch(block)
ax.text(8.4, 0.75, "Instruction\nBlocked", ha="center", va="center",
        fontsize=11, color="white", weight="bold")

# VLA
draw_box(ax, 10.2, 1.8, 2.5, 1.4, C_VLA, "VLA Policy", subtitle="(e.g., RT-2, Octo)")
draw_arrow(ax, 12.8, 2.5, 13.5, 2.5, color="#95a5a6", lw=1.5)

# Robot (grayed out — unreachable for unsafe)
draw_box(ax, 13.5, 2.0, 1.3, 1.0, "#95a5a6", "Robot", fontsize=9)
ax.text(14.15, 1.6, "(not\nreached)", ha="center", fontsize=7, color="#95a5a6")

# ============================================================
# Bottom annotation
# ============================================================
ax.text(7.5, 0.0,
        "The Safety Moderator acts as a pre-filter between instruction input and policy execution, "
        "blocking harmful commands before any physical action occurs.",
        ha="center", va="center", fontsize=10, color="#555555",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.85))

plt.tight_layout(pad=0.3)
plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Architecture diagram saved to: {OUTPUT_PATH}")