"""Render the churnops banner (1280x640 GitHub social-preview size, saved at 2x).

    python docs/assets/make_banner.py   # needs: pip install cairosvg
"""

import math
from pathlib import Path

import cairosvg

W, H = 1280, 640
BG, INK, MUTED, GRID = "#0B1220", "#E8EDF5", "#8B96AD", "#1A2336"
BLUE, TEAL, AMBER, RED, GREEN = "#60A5FA", "#2DD4BF", "#F5B942", "#F87171", "#4ADE80"
OUT = Path(__file__).parent

s: list[str] = []
a = s.append
a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a('<defs><radialGradient id="glow" cx="76%" cy="46%" r="62%"><stop offset="0" stop-color="#18284A"/>'
  f'<stop offset="1" stop-color="{BG}"/></radialGradient>'
  f'<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
  f'<path d="M0 0 L10 5 L0 10 z" fill="{MUTED}"/></marker>'
  f'<marker id="arrA" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
  f'<path d="M0 0 L10 5 L0 10 z" fill="{AMBER}"/></marker></defs>')
a(f'<rect width="{W}" height="{H}" fill="url(#glow)"/>')
for x in range(20, W, 32):
    for y in range(20, H, 32):
        a(f'<circle cx="{x}" cy="{y}" r="1" fill="{GRID}"/>')

# ---- mark: a closed loop with a gate notch and a node
mx, my = 112, 190
a(f'<marker id="arrI" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto">'
  f'<path d="M0 0 L10 5 L0 10 z" fill="{INK}"/></marker>')
a(f'<g transform="translate({mx},{my})">'
  f'<path d="M 25.98 -15 A 30 30 0 1 1 0 -30" fill="none" stroke="{INK}" stroke-width="7" stroke-linecap="round" marker-end="url(#arrI)"/>'
  f'<circle cx="0" cy="0" r="9" fill="{TEAL}"/></g>')
a(f'<text x="80" y="{my + 118}" font-family="Inter Display" font-weight="800" font-size="80" fill="{INK}" letter-spacing="-2">churnops</text>')
a(f'<text x="80" y="{my + 166}" font-family="Inter" font-weight="500" font-size="27" fill="{MUTED}">Production MLOps on Google Cloud</text>')
a(f'<text x="80" y="{my + 200}" font-family="Inter" font-weight="500" font-size="27" fill="{MUTED}">train · gate · ship · monitor · retrain</text>')
chips = ["Optuna + LightGBM", "MLflow", "Cloud Run", "Terraform", "Drift monitoring", "Canary deploys"]
x, y = 80, my + 262
for c in chips:
    w = len(c) * 9.1 + 30
    if x + w > 580:
        x, y = 80, y + 46
    a(f'<rect x="{x}" y="{y - 24}" width="{w}" height="34" rx="17" fill="#121B2E" stroke="#27324B"/>')
    a(f'<text x="{x + 15}" y="{y - 1}" font-family="Inter" font-weight="600" font-size="16" fill="#C9D2E5">{c}</text>')
    x += w + 10

# ---- right: lifecycle loop
cx, cy, R = 935, 245, 138
stages = [("train", "Optuna · MLflow", BLUE), ("gate", "champion vs challenger", AMBER),
          ("deploy", "candidate → canary", TEAL), ("monitor", "PSI · calibration", RED)]
angles = [-90, 0, 90, 180]
pos = [(cx + R * math.cos(math.radians(t)), cy + R * math.sin(math.radians(t))) for t in angles]
# arcs between stages (clockwise)
for i in range(4):
    t0, t1 = math.radians(angles[i] + 21), math.radians(angles[i] + 67)
    x0, y0 = cx + R * math.cos(t0), cy + R * math.sin(t0)
    x1, y1 = cx + R * math.cos(t1), cy + R * math.sin(t1)
    col = "arrA" if i == 3 else "arr"
    stroke = AMBER if i == 3 else MUTED
    dash = ' stroke-dasharray="6 6"' if i == 3 else ""
    a(f'<path d="M{x0:.1f} {y0:.1f} A {R} {R} 0 0 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{stroke}" '
      f'stroke-width="2.5"{dash} marker-end="url(#{col})" opacity="0.9"/>')
a(f'<text x="{cx - R * 0.74 - 6:.0f}" y="{cy - R * 0.74 - 6:.0f}" text-anchor="end" font-family="DejaVu Sans Mono" font-size="13" fill="{AMBER}">drift → retrain</text>')
for (px, py), (name, sub, col) in zip(pos, stages):
    a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="40" fill="#0F1A2E" stroke="{col}" stroke-width="3"/>')
    a(f'<text x="{px:.1f}" y="{py + 6:.1f}" text-anchor="middle" font-family="Inter" font-weight="700" font-size="17" fill="{INK}">{name}</text>')
    if name == "train":
        a(f'<text x="{px:.1f}" y="{py - 52:.1f}" text-anchor="middle" font-family="DejaVu Sans Mono" font-size="13" fill="{MUTED}">{sub}</text>')
    elif name == "deploy":
        a(f'<text x="{px:.1f}" y="{py + 62:.1f}" text-anchor="middle" font-family="DejaVu Sans Mono" font-size="13" fill="{MUTED}">{sub}</text>')
    elif name == "monitor":
        for k, line in enumerate(sub.split(" · ")):
            a(f'<text x="{px - 52:.1f}" y="{py - 4 + k * 18:.1f}" text-anchor="end" font-family="DejaVu Sans Mono" font-size="13" fill="{MUTED}">{line}</text>')
    else:
        for k, line in enumerate(["champion", "vs challenger"]):
            a(f'<text x="{px + 52:.1f}" y="{py - 4 + k * 18:.1f}" text-anchor="start" font-family="DejaVu Sans Mono" font-size="13" fill="{MUTED}">{line}</text>')

# centre: model card readout
a(f'<rect x="{cx - 80}" y="{cy - 56}" width="160" height="112" rx="14" fill="#101A2D" stroke="#27324B"/>')
rows = [("ROC-AUC", "0.825", INK), ("PR-AUC", "0.480", INK), ("ECE", "0.015", GREEN), ("lift@10%", "4.3×", INK)]
for i, (k, v, col) in enumerate(rows):
    yy = cy - 29 + i * 23
    a(f'<text x="{cx - 66}" y="{yy + 4}" font-family="DejaVu Sans Mono" font-size="13" fill="{MUTED}">{k}</text>')
    a(f'<text x="{cx + 66}" y="{yy + 4}" text-anchor="end" font-family="DejaVu Sans Mono" font-weight="bold" font-size="13" fill="{col}">{v}</text>')

# bottom strip: PSI bars for drifted traffic
bx, by = 735, 585
a(f'<text x="{bx}" y="{by - 66}" font-family="DejaVu Sans Mono" font-size="13" fill="{MUTED}">feature drift (PSI)</text>')
bars = [("tickets", 0.42), ("region", 0.22), ("charges", 0.22), ("nps", 0.07), ("tenure", 0.01), ("logins", 0.01), ("plan", 0.0)]
bw, gap, scale = 44, 12, 130
a(f'<line x1="{bx - 6}" y1="{by - 0.25 * scale:.1f}" x2="{bx + len(bars) * (bw + gap)}" y2="{by - 0.25 * scale:.1f}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.8"/>')
a(f'<text x="{bx + len(bars) * (bw + gap) + 6}" y="{by - 0.25 * scale + 4:.1f}" font-family="DejaVu Sans Mono" font-size="12" fill="{RED}">alert</text>')
for i, (name, v) in enumerate(bars):
    h = max(v * scale, 2)
    col = RED if v > 0.25 else AMBER if v > 0.1 else "#3B4A66"
    xx = bx + i * (bw + gap)
    a(f'<rect x="{xx}" y="{by - h:.1f}" width="{bw}" height="{h:.1f}" rx="4" fill="{col}"/>')
    a(f'<text x="{xx + bw / 2}" y="{by + 18}" text-anchor="middle" font-family="DejaVu Sans Mono" font-size="12" fill="{MUTED}">{name}</text>')
a("</svg>")

svg = "\n".join(s)
(OUT / "churnops-banner.svg").write_text(svg)
cairosvg.svg2png(bytestring=svg.encode(), write_to=str(OUT / "churnops-banner.png"), output_width=W * 2, output_height=H * 2)
