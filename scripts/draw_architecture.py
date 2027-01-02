"""Draws images/architecture.png, the picture in the section "Architecture" of the README.

Run from the repository root: uv run python scripts/draw_architecture.py
It is a picture and not a Mermaid diagram, because GitHub did not always draw the diagram.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
INK, GREY, LINE, FILL, BLUE, BAND = "#1f2933", "#6b7785", "#b8c1cc", "white", "#3d5af1", "#f4f6f8"

fig, ax = plt.subplots(figsize=(15, 9.3))
ax.set_xlim(0, 150)
ax.set_ylim(0, 93)
ax.axis("off")


def text(x, y, words, size=13, color=INK, weight="normal", ha="center", va="center"):
    ax.text(x, y, words, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=1.4)


def box(x, y, width, height, fill=FILL, edge=LINE):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec=edge, lw=1.5))


def step(x, y, title, words, width=40, height=12):
    """One box with a bold first line. x, y: lower left corner."""
    box(x, y, width, height)
    text(x + width / 2, y + height - 3, title, 13.5, weight="bold")
    text(x + width / 2, y + (height - 4.6) / 2, words, 12, GREY)


def arrow(start, end, color=GREY, bend=None):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, color=color, lw=2, shrinkA=0, shrinkB=0,
                                 connectionstyle=bend or "arc3"))


LEFT, MIDDLE, RIGHT = 4, 55, 106

# Offline: two rows, data and training
box(0, 41, 150, 52, BAND)
text(4, 89, "Offline: build and train", 16, weight="bold", ha="left")
text(MIDDLE, 89, "runs once, on a laptop", 13, GREY, ha="left")
text(4, 84, "1 · Generate the dataset", 13.5, BLUE, "bold", "left")
step(LEFT, 69, "Experiment design", "400 shops × 4 random seeds")
step(MIDDLE, 69, "AnyLogic simulation", "1,600 runs of 210 days")
step(RIGHT, 69, "Raw data", "one row per run, one row per order")
text(4, 62.5, "2 · Train the model", 13.5, BLUE, "bold", "left")
step(LEFT, 44, "Prepare", "leave out shops above 95 % load,\ncut the warm-up, log(p90) as target,\nadd load formulas", height=16)
step(MIDDLE, 44, "Compare models", "Ridge, random forest, XGBoost,\nLightGBM: cross-validation by shop,\ncompared with a perfect model", height=16)
step(RIGHT, 44, "Model file", "both trained models\nand the ranges of the training data", height=16)
for y in (75, 52):
    arrow((LEFT + 40, y), (MIDDLE, y))
    arrow((MIDDLE + 40, y), (RIGHT, y))
ax.plot([126, 126, 41], [69, 65.5, 65.5], color=GREY, lw=2, solid_joinstyle="round")
arrow((41, 65.7), (41, 60))

# Online: one row; the model file goes down and back to the left
box(0, 0, 150, 33, BAND)
text(4, 29, "Online: answer requests", 16, weight="bold", ha="left")
text(MIDDLE, 29, "in milliseconds, without AnyLogic", 13, GREY, ha="left")
text(4, 24, "3 · Package", 13.5, BLUE, "bold", "left")
text(55, 24, "4 · Deploy and use", 13.5, BLUE, "bold", "left")
step(LEFT, 4, "Web API in a Docker image", "FastAPI: checks the 9 inputs, then\ngives a date, a date with a warning,\nor no date", height=16)
step(MIDDLE, 4, "AWS Lambda", "runs the Docker image\nbehind a public address", height=16)
step(RIGHT, 4, "Users", "the web app, a planner in the\nbrowser (/docs), other programs", height=16)
arrow((LEFT + 40, 12), (MIDDLE, 12))
arrow((RIGHT, 14), (MIDDLE + 40, 14))
arrow((MIDDLE + 40, 10), (RIGHT, 10))
text(100.5, 16.2, "request", 11, GREY)
text(100.5, 7.6, "answer", 11, GREY)
ax.plot([126, 126, 41], [44, 37, 37], color=GREY, lw=2, solid_joinstyle="round")
arrow((41, 37.2), (41, 20))
text(83, 38.7, "the model file is copied into the image", 12, GREY)

fig.savefig("images/architecture.png", dpi=110, bbox_inches="tight", pad_inches=0.15, facecolor="white")
