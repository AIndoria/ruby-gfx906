import math, os
OUT = os.path.dirname(os.path.abspath(__file__))  # writes next to this script
C = 60.0  # symbol centre, viewBox 0 0 120 120
DIE, DIE_EDGE, SOCKET, TILE = "#2A2E35", "#4A505A", "#17191D", "#353A42"
RED = "#D4143F"
SHADES = ["#7E0C22", "#9B111E", "#B8122F", "#D4143F", "#E8336A"]  # dark -> light

def f(v): return f"{v:.2f}".rstrip("0").rstrip(".")
def pts(p): return " ".join(f"{f(x)},{f(y)}" for x, y in p)
def rot(p, k):  # rotate point k*90 deg about centre
    x, y = p[0] - C, p[1] - C
    for _ in range(k): x, y = -y, x
    return (x + C, y + C)

TILE0, TS, GAP = 12.0, 21.0, 4.0
tiles = [TILE0 + i * (TS + GAP) for i in range(4)]   # 12, 37, 62, 87

def die_and_grid():
    s = [f'<rect x="4" y="4" width="112" height="112" rx="11" fill="{DIE}" stroke="{DIE_EDGE}" stroke-width="2"/>']
    for i, x in enumerate(tiles):
        for j, y in enumerate(tiles):
            if i in (1, 2) and j in (1, 2): continue
            s.append(f'<rect x="{f(x)}" y="{f(y)}" width="{f(TS)}" height="{f(TS)}" rx="2.5" fill="{TILE}"/>')
    s.append(f'<rect x="{f(tiles[1])}" y="{f(tiles[1])}" width="{f(2*TS+GAP)}" height="{f(2*TS+GAP)}" rx="3" fill="{SOCKET}"/>')
    return s

def crystal(apothem=23.0, table=0.34):
    R = apothem / math.cos(math.pi / 8)
    ang = [math.pi / 8 + k * math.pi / 4 for k in range(8)]
    outer = [(C + R * math.cos(a), C + R * math.sin(a)) for a in ang]
    inner = [(C + R * table * math.cos(a), C + R * table * math.sin(a)) for a in ang]
    light = (-0.6, -0.8)
    s = []
    for k in range(8):
        k2 = (k + 1) % 8
        for tri, bias in (((outer[k], outer[k2], inner[k]), 0.0), ((outer[k2], inner[k2], inner[k]), -0.35)):
            cx = sum(p[0] for p in tri) / 3 - C; cy = sum(p[1] for p in tri) / 3 - C
            n = math.hypot(cx, cy); d = (cx * light[0] + cy * light[1]) / n + bias
            idx = max(0, min(3, int(round((d + 1.35) / 2.35 * 3))))
            s.append(f'<polygon points="{pts(tri)}" fill="{SHADES[idx]}"/>')
    s.append(f'<polygon points="{pts(inner)}" fill="{SHADES[3]}"/>')
    s.append(f'<polygon points="{pts(outer)}" fill="none" stroke="#14161A" stroke-width="1.6" stroke-linejoin="round"/>')
    return s

def traces():
    s = []
    # top side, mirrored by 90-degree rotation to all four sides
    top = []
    for x0, x1 in ((52, 42), (56, 50), (64, 70), (68, 78)):
        dx = abs(x1 - x0)
        top.append([(x0, 37.5), (x0, 35), (x1, 35 - dx), (x1, 22.5)])
    for k in range(4):
        for path in top:
            p = [rot(q, k) for q in path]
            s.append(f'<polyline points="{pts(p)}" fill="none" stroke="{RED}" stroke-width="1.5" stroke-linejoin="round"/>')
            ex, ey = rot((path[-1][0], 19.5), k)
            s.append(f'<rect x="{f(ex-2.6)}" y="{f(ey-2.6)}" width="5.2" height="5.2" fill="none" stroke="{RED}" stroke-width="1.4"/>')
    for k in range(4):  # corner pads
        x, y = rot((16.5, 16.5), k)
        s.append(f'<rect x="{f(x-2.5)}" y="{f(y-2.5)}" width="5" height="5" fill="{RED}"/>')
    return s

def symbol(detail=True):
    if detail: return die_and_grid() + traces() + crystal()
    return [f'<rect x="4" y="4" width="112" height="112" rx="16" fill="{DIE}" stroke="{DIE_EDGE}" stroke-width="3"/>'] + crystal(apothem=38)

# wordmark "ruby": geometric, drawn as paths (no font needed). Baseline 0, x-height 56, ascender 80, descender 24.
W = 16.0
def wordmark(color):
    h = W / 2
    g = []
    sk = f'fill="none" stroke="{color}" stroke-width="{f(W)}" stroke-linecap="butt"'
    # r (0..34)
    r1 = 28 - h
    g.append(f'<path d="M{h},0 V-56 M{h},-28 A{r1},{r1} 0 0 1 {h+r1},-{56-h} H36" {sk}/>')
    # u (42..92)
    ox = 42
    ru = (50 - 2*h) / 2
    g.append(f'<path d="M{ox+h},-56 V-{ru+h} A{ru},{ru} 0 0 0 {ox+50-h},-{ru+h} M{ox+50-h},-56 V0" {sk}/>')
    # b (100..156)
    ox = 100
    g.append(f'<path d="M{ox+h},-80 V0" {sk}/>')
    g.append(f'<circle cx="{ox+28}" cy="-28" r="{28-h}" {sk}/>')
    # y (164..215)
    ox = 164
    g.append(f'<polygon points="{ox+35},-56 {ox+51.5},-56 {ox+19.5},24 {ox+3},24" fill="{color}"/>')
    g.append(f'<polygon points="{ox},-56 {ox+16.5},-56 {ox+31},-6 {ox+15},-6" fill="{color}"/>')
    return g

def svg(w, h, body, bg=None, title="ruby"):
    b = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(w)} {f(h)}" width="{f(w)}" height="{f(h)}">', f'<title>{title}</title>']
    if bg: b.append(f'<rect width="100%" height="100%" fill="{bg}"/>')
    return "\n".join(b + body + ["</svg>\n"])

def lockup(text_color, bg=None):
    # symbol scaled so it spans b-ascender top (-80) to y-descender bottom (+24) = 104 units
    pad = 24; sc = 104 / 112
    sym = [f'<g transform="translate({f(pad - 4*sc)},{f(pad - 4*sc)}) scale({f(sc)})">'] + symbol() + ["</g>"]
    tx = pad + 104 + 26
    word = [f'<g transform="translate({f(tx)},{f(pad + 80)})">'] + wordmark(text_color) + ["</g>"]
    return svg(tx + 215 + pad, 104 + 2 * pad, sym + word, bg)

files = {
    "ruby-logo-dark.svg": lockup("#FFFFFF"),            # for dark backgrounds
    "ruby-logo-light.svg": lockup("#14161A"),           # for light backgrounds
    "ruby-logo-dark-bg.svg": lockup("#FFFFFF", "#14161A"),
    "ruby-symbol.svg": svg(120, 120, symbol()),
    "ruby-icon.svg": svg(120, 120, symbol(detail=False)),  # small sizes: no traces or pads
}
for n, t in files.items():
    open(os.path.join(OUT, n), "w", encoding="utf-8").write(t)

prev = ['<!doctype html><meta charset="utf-8"><title>ruby logo</title><style>body{margin:0;font:14px sans-serif}'
        '.d{background:#14161A;color:#aaa}.l{background:#F4F4F6;color:#555}section{padding:28px 32px;display:flex;gap:28px;align-items:center;flex-wrap:wrap}</style>']
for cls, logo in (("d", "ruby-logo-dark.svg"), ("l", "ruby-logo-light.svg")):
    prev.append(f'<section class="{cls}"><img src="{logo}" width="560"><img src="ruby-symbol.svg" width="128">'
                f'<img src="ruby-icon.svg" width="64"><img src="ruby-icon.svg" width="32"><img src="ruby-icon.svg" width="16"></section>')
open(os.path.join(OUT, "preview.html"), "w", encoding="utf-8").write("\n".join(prev))
print("ok")
