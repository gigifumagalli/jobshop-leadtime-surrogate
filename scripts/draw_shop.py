"""Draws images/job_shop.png, the picture of the simulated shop in the README. It is a schematic, not simulation output.

Run from the repository root: uv run python scripts/draw_shop.py
With "dark" as last word it draws images/job_shop_dark.png, for the dark mode of the web app.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]

DARK = sys.argv[-1] == "dark"
if DARK:
    INK, GREY, LINE, FILL, PAPER = "#edf2f7", "#9fb0c4", "#4a5b70", "#232d3a", "#181f29"
    INPUT, TEAM, TEAM_LINE, REPAIR = "#7db4fb", "#1b2e4b", "#36557f", "#ff8a7a"
else:
    INK, GREY, LINE, FILL, PAPER = "#1f2933", "#6b7785", "#b8c1cc", "#f4f6f8", "white"
    INPUT, TEAM, TEAM_LINE, REPAIR = "#3d5af1", "#eef1ff", "#c5cffb", "#c0392b"  # INPUT: colour of the 9 inputs of the model
SMALL, MEDIUM, LARGE = "#8ecae6", "#2a9d8f", "#e76f51"  # the three order types
SIZE = {SMALL: 2.0, MEDIUM: 2.8, LARGE: 3.8}

fig, ax = plt.subplots(figsize=(15, 7.9))
ax.set_xlim(0, 150)
ax.set_ylim(0, 79)
ax.axis("off")


def text(x, y, words, size=12, color=INK, weight="normal", ha="center", va="center"):
    ax.text(x, y, words, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=1.35)


def input_label(x, y, words, ha="center"):
    text(x, y, words, 11, INPUT, "bold", ha)


def box(x, y, width, height, fill=FILL, edge=LINE, radius=1.0):
    style = f"round,pad=0,rounding_size={radius}"
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=style, fc=fill, ec=edge, lw=1.5))


def order(x, y, kind):
    ax.add_patch(Rectangle((x, y), SIZE[kind], SIZE[kind], fc=kind, ec=PAPER, lw=1))


def arrow(start, end, color=GREY, line="-", width=2.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16, color=color, lw=width, ls=line,
                                 shrinkA=0, shrinkB=0))


def fitter(x, y):
    ax.add_patch(Circle((x, y + 2.1), 0.85, fc=INK, ec="none"))
    ax.add_patch(FancyBboxPatch((x - 1.05, y - 1.3), 2.1, 2.3, boxstyle="round,pad=0,rounding_size=.8", fc=INK, ec="none"))


# Title, lead time, names of the steps
text(2, 76, "The simulated job shop", 19, INK, "bold", "left")
text(2, 72, "Simulated in AnyLogic. Every order goes through four steps. The 9 inputs of the model are in blue.", 12.5, GREY, ha="left")
arrow((5, 66), (145, 66), INK, width=1.6, style="<|-|>")
ax.text(75, 66, "  lead time of an order: from its arrival to its shipping  ", fontsize=12.5, fontweight="bold", ha="center",
        va="center", color=INK, bbox={"fc": PAPER, "ec": "none", "pad": 2})
for x, name in [(11, "Orders arrive"), (41, "1 · Machining"), (76, "2 · Assembly"), (119, "3 · Test"), (142, "4 · Shipping")]:
    text(x, 61, name, 14, INK, "bold")

# Arrivals
order(4, 45, LARGE)
order(9.5, 45, SMALL)
order(13, 45, MEDIUM)
arrow((18, 46), (25, 46))
input_label(11, 39.5, "orders per day\nshare of large orders")

# Machining: 2 machines, one of them under repair
text(28.7, 51.5, "queue", 10.5, GREY)
order(27.5, 47, SMALL)
order(27.5, 43.2, MEDIUM)
box(33, 48, 16, 8.2)
box(33, 38, 16, 8.2)
text(37.6, 52.1, "CNC 1", 11.5, INK, "bold")
text(37.6, 42.1, "CNC 2", 11.5, INK, "bold")
order(43.2, 50.2, LARGE)
text(45, 42.1, "under\nrepair", 9.5, REPAIR, "bold")
input_label(41, 31.8, "hours between breakdowns\nhours per repair\nhours per changeover")
arrow((50, 46), (56, 46))

# Assembly: 4 bays, all taken, so one order waits
text(60.4, 49.8, "queue", 10.5, GREY)
order(59, 44.6, MEDIUM)
for number, (x, y, kind) in enumerate([(65, 48, LARGE), (77, 48, SMALL), (65, 38, MEDIUM), (77, 38, SMALL)], start=1):
    box(x, y, 10.6, 8.2)
    text(x + 2.4, y + 6.4, f"Bay {number}", 8.8, GREY)
    order(x + 5.6, y + 1.5, kind)
arrow((88.6, 46), (94, 46))

# Waiting places and test stand
text(98, 57, "waiting places", 10.5, GREY)
for i in range(3):
    box(95.5, 40.3 + i * 4.7, 4.6, 4.2, PAPER, radius=0.4)
order(96.4, 41, MEDIUM)
input_label(98, 35.4, "number of\nwaiting places")
arrow((101.5, 46), (109, 46))
box(110.5, 40, 17, 13)
text(119, 50.6, "one test stand", 10.5, GREY)
order(117.2, 43, LARGE)
input_label(119, 34.6, "hours between breakdowns\nhours per repair")
arrow((128.8, 46), (136, 46))

# Shipped orders
order(138, 46.5, MEDIUM)
order(142, 46.5, SMALL)
order(139, 42, LARGE)

# The team of fitters: 5 in the bays (2 for the large order), 1 at the test stand
box(60, 8, 64, 12.5, TEAM, TEAM_LINE)
text(63, 17, "One team of fitters for both steps", 12.5, INK, "bold", "left")
input_label(63, 12.2, "number of fitters", ha="left")
for i in range(6):
    fitter(98 + i * 4.2, 12.4)
arrow((76, 20.8), (76, 36.5), INPUT, "--", 1.6, "<|-|>")
text(77.5, 26.5, "1 fitter per order,\n2 for a large one", 10.5, GREY, ha="left")
arrow((119, 20.8), (119, 31), INPUT, "--", 1.6, "<|-|>")
text(117.8, 26, "1 fitter per test", 10.5, GREY, ha="right")

# Legend and what the model predicts
for y, kind, name in [(20, SMALL, "small order"), (15.4, MEDIUM, "medium order"), (10, LARGE, "large order")]:
    order(4, y, kind)
    text(10, y + 1.4, name, 11, INK, ha="left")
text(33, 18.6, "The model predicts:", 12, GREY, ha="left")
text(33, 16.6, "90th percentile (p90)\nof the lead time", 13.5, INK, "bold", "left", "top")
text(33, 8.6, "9 out of 10 orders ship\nwithin this time", 11, GREY, ha="left", va="top")

names = [word for word in sys.argv[1:] if word != "dark"]
fig.savefig(names[0] if names else f"images/job_shop{'_dark' if DARK else ''}.png", dpi=130, bbox_inches="tight", facecolor=PAPER)
