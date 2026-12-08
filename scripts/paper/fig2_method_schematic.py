import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

INK = "#1f2933"; MUTED = "#7b8794"; GRID = "#d9e2ec"
RAD = "#2f6fb0"; DS = "#c2410c"; LEAK = "#fde2d3"; OK = "#2f855a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})

fig = plt.figure(figsize=(10, 6.4))
# ---------------- Panel a: timeline ----------------
ax = fig.add_axes([0.06, 0.50, 0.90, 0.44]); ax.set_xlim(-4, 60); ax.set_ylim(-0.6, 3.1); ax.axis("off")
ax.text(-4, 3.05, "a  Where notes enter one admission's timeline", fontsize=11, fontweight="bold", va="top")
rows = {"Chart-time placement\n(leaky comparison)": 2.0, "Availability-aware placement\nt_avail = max(chart, store)": 0.9}
admit, disch = 0, 49
rr_chart, rr_store = 4, 11
ds_chart, ds_store = 28, 54          # DS chart time = date at 00:00 inside the stay; stored after discharge
for label, y in rows.items():
    ax.plot([0, 58], [y, y], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    ax.text(-0.8, y, label, ha="right", va="center", fontsize=8.5)
    for t in range(1, 49, 3): ax.plot([t, t], [y-0.09, y+0.09], color=MUTED, lw=0.8, zorder=2)  # structured events
# encounter bounds
for x, lab in [(admit, "admission"), (disch, "discharge")]:
    ax.axvline(x, color=INK, lw=1, ls="-", ymin=0.12, ymax=0.83)
    ax.text(x, 2.62, lab, ha="center", fontsize=8)
# landmarks
for L in (12, 24, 48):
    ax.axvline(L, color=MUTED, lw=0.8, ls=":", ymin=0.12, ymax=0.83)
    ax.text(L, -0.35, f"+{L} h", ha="center", fontsize=8, color=MUTED)
ax.text(36, -0.35, "landmarks", ha="center", fontsize=8, color=MUTED)
# leak shading on chart-time row
ax.add_patch(Rectangle((ds_chart, 1.72), disch - ds_chart, 0.56, color=LEAK, zorder=0))
ax.add_patch(Rectangle((rr_chart, 1.72), rr_store - rr_chart, 0.56, color=LEAK, zorder=0))
def note(x, y, c, txt):
    ax.scatter([x], [y], s=120, marker="D", color=c, zorder=4, edgecolor="white", linewidth=1)
    ax.text(x, y + 0.27, txt, ha="center", fontsize=8, color=c, fontweight="bold")
note(rr_chart, 2.0, RAD, "RR"); note(ds_chart, 2.0, DS, "DS")
note(rr_store, 0.9, RAD, "RR"); note(ds_store, 0.9, DS, "DS")
ax.annotate("chart time = date at 00:00,\nbefore the patient leaves", xy=(ds_chart, 1.85), xytext=(20, 1.35),
            fontsize=7.5, color=DS, ha="center", arrowprops=dict(arrowstyle="-", color=DS, lw=0.8))
ax.annotate("stored after discharge:\ncontext for later encounters", xy=(ds_store, 0.78), xytext=(54, 0.25),
            fontsize=7.5, color=DS, ha="center", arrowprops=dict(arrowstyle="-", color=DS, lw=0.8))
ax.text(7.5, 2.36, "report charted,\nnot yet signed", fontsize=7, color=RAD, ha="center", va="bottom")
ax.text(38.5, 2.36, "own discharge summary visible\nat the +48 h landmark (leak)", fontsize=7, color=DS, ha="center", va="bottom")

# ---------------- Panel b: strategies ----------------
fig.text(0.06, 0.44, "b  Three ways a readable note enters the model", fontsize=11, fontweight="bold", va="top")
bx = fig.add_axes([0.06, 0.03, 0.90, 0.37]); bx.set_xlim(0, 107); bx.set_ylim(0, 30); bx.axis("off")
def tok(x, y, w, txt, fc="#f0f4f8", ec=MUTED, tc=INK, bold=False):
    bx.add_patch(FancyBboxPatch((x, y), w, 3.2, boxstyle="round,pad=0.25,rounding_size=0.6", fc=fc, ec=ec, lw=0.8))
    bx.text(x + w/2, y + 1.6, txt, ha="center", va="center", fontsize=7.3, color=tc, fontweight="bold" if bold else None)
    return x + w + 1.2
rowsb = [("M  note marker", 24.5), ("C  concept tokens", 15.5), ("E  cross-attention", 5)]
for lab, y in rowsb: bx.text(0, y + 1.6, lab, va="center", fontsize=9, fontweight="bold")
ctx = ["…", "LAB//…", "1h–2h"]
# M
x = 22
for t in ctx: x = tok(x, 24.5, 5.5, t)
x = tok(x, 24.5, 15, "NOTE//RADIOLOGY", fc="#dbeafe", ec=RAD, tc=RAD, bold=True)
x = tok(x, 24.5, 5.5, "30m–1h"); bx.text(x + 1, 26.1, "one marker, no content: about 2 extra tokens per note", va="center", fontsize=7.5, color=MUTED)
# C
x = 22
for t in ctx: x = tok(x, 15.5, 5.5, t)
x = tok(x, 15.5, 15, "NOTE//RADIOLOGY", fc="#dbeafe", ec=RAD, tc=RAD, bold=True)
for t, w in [("CUI//pneumonia", 11), ("CUI//pleural effusion", 14), ("NEG", 4.5), ("CUI//pneumothorax", 12.5)]:
    x = tok(x, 15.5, w, t, fc="#e6f4ea", ec=OK, tc=OK)
bx.text(22, 13.2, "UMLS concepts from impression/findings, negation kept; ordinary tokens, so rollouts can also generate them",
        fontsize=7.5, color=MUTED)
# E
x = 22
bx.add_patch(FancyBboxPatch((22, 3.2), 16, 6.2, boxstyle="round,pad=0.3,rounding_size=0.8", fc="#fff7ed", ec=DS, lw=0.8))
bx.text(30, 6.3, "frozen text encoder\n→ 8 latent vectors", ha="center", va="center", fontsize=7.5, color=DS)
bx.add_patch(FancyBboxPatch((58, 3.2), 30, 6.2, boxstyle="round,pad=0.3,rounding_size=0.8", fc="#f0f4f8", ec=MUTED, lw=0.8))
bx.text(73, 6.3, "ETHOS decoder layers\n(gated cross-attention, gate starts at 0)", ha="center", va="center", fontsize=7.5)
bx.add_patch(FancyArrowPatch((38.6, 6.3), (57.4, 6.3), arrowstyle="-|>", mutation_scale=10, color=INK, lw=0.9))
bx.text(48, 5.4, "token at time t sees only\nnotes with t_avail < t", ha="center", va="top", fontsize=7, color=MUTED)
bx.text(90, 6.3, "note set fixed\nduring rollouts", va="center", fontsize=7.5, color=MUTED)

fig.savefig("fig2_method_schematic.png", dpi=220, bbox_inches="tight", facecolor="white")
