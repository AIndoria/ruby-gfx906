#!/usr/bin/env python3
"""Draw Ruby's benchmark history from bench/results.csv. No dependencies.

Writes bench/charts/<metric>-light.svg and -dark.svg (small multiples: one panel per model, Ruby vs the
same-day llama.cpp-gfx906 number, context 0 only) and bench/latest.md (the same data as a table).
Usage: python3 bench/chart.py [results.csv]
"""
import csv
import os
import sys
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results.csv")
OUT = os.path.join(HERE, "charts")

METRICS = OrderedDict([("decode_mtp", "Decode with MTP, prose prompt"), ("decode", "Decode"),
                       ("pp512", "Prefill, 512-token prompt"),
                       ("pp8192", "Prefill, 8192-token prompt, sustained (2nd run)")])
# Rows a metric's chart and table use when several kinds exist: notes must contain this tag. A model with no
# tagged rows for that metric falls back to all of its rows.
PREFER = {"decode_mtp": "prose", "pp8192": "run 2"}
MODEL_ORDER = ["UD-IQ3_XXS", "GSQ-IQ2_S", "GSQ-IQ3_XXS", "Huihui-Q4_K_M"]
MODEL_NAMES = {"UD-IQ3_XXS": "Qwen3.8-27B UD-IQ3_XXS", "GSQ-IQ2_S": "Qwen3.8-27B GSQ IQ2_S",
               "GSQ-IQ3_XXS": "Qwen3.8-27B GSQ IQ3_XXS", "Huihui-Q4_K_M": "Qwen3.8-27B Huihui Q4_K_M"}
# Ruby red vs blue: validated (lightness, chroma, CVD, contrast all pass on each surface). Fork is also dashed.
THEMES = {
    "light": dict(bg="#FCFCFB", ink="#0B0B0B", ink2="#52514E", muted="#898781", grid="#E1E0D9", axis="#C3C2B7",
                  ruby="#D4143F", fork="#2A78D6"),
    "dark": dict(bg="#14161A", ink="#F0EFEC", ink2="#C3C2B7", muted="#898781", grid="#2C2C2A", axis="#383835",
                 ruby="#F0446F", fork="#3987E5"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
PW, PH, COLS = 440, 230, 2            # panel size, panels per row
PAD_L, PAD_R, PAD_T, PAD_B = 48, 64, 34, 30


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load():
    data = defaultdict(lambda: defaultdict(OrderedDict))   # metric -> model -> date -> (ruby, fork, commit)
    with open(SRC, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r.get("date", ""))
    rows = [r for r in rows if num(r.get("value")) is not None and (num(r.get("ctx")) or 0) == 0]
    tagged = {(r["metric"], r["model"]) for r in rows
              if r["metric"] in PREFER and PREFER[r["metric"]] in (r.get("notes") or "")}
    # a row without a fork number borrows one measured the same day for the same model and metric
    same_day_fork = {}
    for r in rows:
        if num(r.get("fork_value")) is not None:
            same_day_fork[(r["metric"], r["model"], r["date"])] = num(r["fork_value"])
    for r in rows:
        if num(r.get("fork_value")) is None and (r["metric"], r["model"], r["date"]) in same_day_fork:
            r = dict(r, fork_value=same_day_fork[(r["metric"], r["model"], r["date"])])
        tag = PREFER.get(r["metric"])
        if tag and (r["metric"], r["model"]) in tagged and tag not in (r.get("notes") or ""):
            continue
        data[r["metric"]][r["model"]][r["date"]] = (num(r["value"]), num(r.get("fork_value")), r.get("commit", ""))
    return data


def nice_max(v):
    for step in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if v / step <= 6:
            return step * (int(v / step) + 1), step
    return v * 1.1, v / 5


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def order(keys):
    return [m for m in MODEL_ORDER if m in keys] + sorted(m for m in keys if m not in MODEL_ORDER)


def chart(metric, models, t):
    dates = sorted({d for m in models.values() for d in m})
    top = max(max(v[0], v[1] or 0) for m in models.values() for v in m.values())
    ymax, ystep = nice_max(top)
    names = order(models)
    cols = min(COLS, len(names))
    rows = (len(names) + cols - 1) // cols
    W, HEAD = max(cols * PW, 640), 72
    H = HEAD + rows * PH + 8
    title = esc(METRICS.get(metric, metric))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<title>Ruby: {title}, tok/s</title>',
         '<desc>Ruby versus the same-day llama.cpp-gfx906 number, one panel per model, context 0. '
         'The same data as a table: bench/latest.md</desc>',
         f'<rect width="100%" height="100%" rx="8" fill="{t["bg"]}"/>',
         f'<text x="20" y="30" font-size="17" font-weight="600" fill="{t["ink"]}">{title}'
         f'<tspan dx="10" font-weight="400" font-size="14" fill="{t["ink2"]}">tok/s on one MI50 32 GB, higher is better</tspan></text>']
    lx = 20
    for lab, col, dash in (("Ruby", t["ruby"], ""), ("llama.cpp-gfx906, same day", t["fork"], ' stroke-dasharray="6 4"')):
        o.append(f'<line x1="{lx}" y1="52" x2="{lx + 24}" y2="52" stroke="{col}" stroke-width="2"{dash}/>'
                 f'<circle cx="{lx + 12}" cy="52" r="4" fill="{col}" stroke="{t["bg"]}" stroke-width="2"/>'
                 f'<text x="{lx + 32}" y="56" font-size="12" fill="{t["ink2"]}">{lab}</text>')
        lx += 32 + int(6.6 * len(lab)) + 28
    o.append(f'<text x="{W - 20}" y="56" font-size="11" text-anchor="end" fill="{t["muted"]}">updated {dates[-1]}</text>')

    for i, name in enumerate(names):
        ox, oy = (i % cols) * PW, HEAD + (i // cols) * PH
        x0, x1, y0, y1 = ox + PAD_L, ox + PW - PAD_R, oy + PH - PAD_B, oy + PAD_T

        def X(d):
            return (x0 + x1) / 2 if len(dates) == 1 else x0 + (x1 - x0) * dates.index(d) / (len(dates) - 1)

        def Y(v):
            return y0 - (y0 - y1) * v / ymax

        o.append(f'<text x="{x0}" y="{oy + 20}" font-size="13" font-weight="600" fill="{t["ink"]}">'
                 f'{esc(MODEL_NAMES.get(name, name))}</text>')
        k = 0.0
        while k <= ymax + 1e-9:
            yy = Y(k)
            o.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{t["axis"] if k == 0 else t["grid"]}" stroke-width="1"/>'
                     f'<text x="{x0 - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{t["muted"]}">{k:g}</text>')
            k += ystep
        for d in ((dates[0], dates[-1]) if len(dates) > 1 else dates):
            o.append(f'<text x="{X(d):.1f}" y="{y0 + 18}" font-size="11" text-anchor="middle" fill="{t["muted"]}">{d[5:]}</text>')
        pts = models[name]
        for key, col, dash, ink in ((1, t["fork"], ' stroke-dasharray="6 4"', t["ink2"]), (0, t["ruby"], "", t["ink"])):
            ser = [(X(d), Y(v[key]), v[key]) for d, v in pts.items() if v[key] is not None]
            if not ser:
                continue
            if len(ser) > 1:
                o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"{dash} points="'
                         + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in ser) + '"/>')
            for x, y, v in ser:
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="{t["bg"]}" stroke-width="2"/>')
            x, y, v = ser[-1]
            o.append(f'<text x="{x + 9:.1f}" y="{y + 4:.1f}" font-size="12" font-weight="{600 if key == 0 else 400}" '
                     f'fill="{ink}">{v:g}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    data = load()
    os.makedirs(OUT, exist_ok=True)
    table = ["# Latest results", "",
             "Context 0, tok/s on one MI50 32 GB. Generated by `bench/chart.py` from `bench/results.csv`; do not edit.", "",
             "| Model | Metric | Ruby | llama.cpp-gfx906 | Ratio | Date | Commit |", "|---|---|---|---|---|---|---|"]
    for metric in [m for m in METRICS if m in data] + sorted(m for m in data if m not in METRICS):
        for theme, t in THEMES.items():
            with open(os.path.join(OUT, f"{metric}-{theme}.svg"), "w", encoding="utf-8", newline="\n") as f:
                f.write(chart(metric, data[metric], t))
        for model in order(data[metric]):
            d, (v, fv, c) = next(reversed(data[metric][model].items()))
            ratio = f"{v / fv:.2f}x" if fv else ""
            fork = "" if fv is None else f"{fv:g}"
            table.append(f"| {MODEL_NAMES.get(model, model)} | {METRICS.get(metric, metric)} | {v:g} | {fork} | "
                         f"{ratio} | {d} | {c} |")
        print(f"{metric}: {len(data[metric])} models")
    with open(os.path.join(HERE, "latest.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
