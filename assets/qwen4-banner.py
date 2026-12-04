#!/usr/bin/env python3
"""Qwen4-35B-A3B v1.1 status banner for the README: assets/qwen4-{light,dark}.svg. Edit STEPS as work lands."""
import os, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
THEMES = {
    "light": dict(bg="#FCFCFB", ink="#0B0B0B", ink2="#52514E", muted="#898781", line="#E1E0D9", ruby="#D4143F",
                  done="#1A7F4B", todo="#C3C2B7"),
    "dark": dict(bg="#14161A", ink="#F0EFEC", ink2="#C3C2B7", muted="#898781", line="#2C2C2A", ruby="#F0446F",
                 done="#3FB97A", todo="#55554F"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
# (label, state): done / now / next
STEPS = [("Loads and generates", "done"), ("Matches llama.cpp (KLD)", "now"), ("Speed work", "next"),
         ("Release in v1.1", "next")]
SUB = "Already runs on Ruby. Next: beat llama.cpp on one MI50 32 GB (upstream: 60.6 tok/s decode, 1152 tok/s prefill, 190 W)."


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(t):
    W, H = 960, 150
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         '<title>Qwen4-35B-A3B on Ruby: in progress for v1.1</title>',
         f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8" fill="{t["bg"]}" stroke="{t["line"]}"/>',
         f'<rect x="0" y="0" width="6" height="{H}" rx="3" fill="{t["ruby"]}"/>',
         f'<text x="28" y="40" font-size="12" font-weight="600" letter-spacing="1.2" fill="{t["ruby"]}">IN PROGRESS · v1.1</text>',
         f'<text x="28" y="70" font-size="24" font-weight="700" fill="{t["ink"]}">Qwen4-35B-A3B on gfx906</text>',
         f'<text x="28" y="94" font-size="13" fill="{t["ink2"]}">{esc(SUB)}</text>']
    x0, x1, y = 28, W - 40, 126
    n = len(STEPS)
    gap = (x1 - x0) / n
    for i, (lab, st) in enumerate(STEPS):
        cx = x0 + 8 + i * gap
        col = t["done"] if st == "done" else (t["ruby"] if st == "now" else t["todo"])
        if i < n - 1:
            nxt = STEPS[i + 1][1]
            lc = t["done"] if st == "done" and nxt != "next" else t["line"]
            lx = cx + 14 + 7.2 * len(lab) + 10   # after the label (about 7 px a character at 13 px)
            o.append(f'<line x1="{lx:.1f}" y1="{y - 4}" x2="{cx + gap - 12:.1f}" y2="{y - 4}" stroke="{lc}" stroke-width="2"/>')
        if st == "done":
            o.append(f'<circle cx="{cx:.1f}" cy="{y - 4}" r="7" fill="{col}"/>'
                     f'<path d="M{cx - 3.5:.1f} {y - 4} l2.5 2.5 l4.5 -5" fill="none" stroke="{t["bg"]}" stroke-width="2"/>')
        elif st == "now":
            o.append(f'<circle cx="{cx:.1f}" cy="{y - 4}" r="7" fill="none" stroke="{col}" stroke-width="2"/>'
                     f'<circle cx="{cx:.1f}" cy="{y - 4}" r="3" fill="{col}"/>')
        else:
            o.append(f'<circle cx="{cx:.1f}" cy="{y - 4}" r="6" fill="none" stroke="{col}" stroke-width="2"/>')
        ink = t["ink"] if st != "next" else t["muted"]
        o.append(f'<text x="{cx + 14:.1f}" y="{y}" font-size="13" font-weight="{600 if st == "now" else 400}" fill="{ink}">{esc(lab)}</text>')
    o.append("</svg>")
    return "\n".join(o)


os.makedirs(OUT, exist_ok=True)
for name, t in THEMES.items():
    with open(os.path.join(OUT, f"qwen4-{name}.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(svg(t))
print("wrote", OUT)
