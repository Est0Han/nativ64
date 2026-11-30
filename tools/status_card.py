#!/usr/bin/env python3
"""Render docs/status.json as a self-contained SVG pipeline card.

    python3 -I tools/status_card.py docs/status.json docs/status-pipeline.svg [--dark]

Standard library only. The card carries its own solid background and an internal
stylesheet with a dark palette under prefers-color-scheme, so it reads on GitHub in
both themes. --dark forces the dark palette (for renderers that ignore media queries).
"""
import json
import sys
from xml.sax.saxutils import escape

W, PAD = 800, 24
BOX_X, BOX_W = PAD, W - 2 * PAD
FONT = "ui-sans-serif,system-ui,-apple-system,'Segoe UI',Roboto,sans-serif"

LIGHT = {"bg": "#ffffff", "box": "#f6f8fa", "line": "#d0d7de", "fg": "#1f2328",
         "mute": "#59636e", "track": "#d8dee4", "fill": "#1a7f37", "arrow": "#8c959f"}
DARK = {"bg": "#161b22", "box": "#0d1117", "line": "#30363d", "fg": "#e6edf3",
        "mute": "#9198a1", "track": "#30363d", "fill": "#3fb950", "arrow": "#6e7681"}


def style(force_dark: bool) -> str:
    def block(p):
        return (f".bg{{fill:{p['bg']}}}.box{{fill:{p['box']};stroke:{p['line']}}}"
                f".fg{{fill:{p['fg']}}}.mute{{fill:{p['mute']}}}.track{{fill:{p['track']}}}"
                f".fill{{fill:{p['fill']}}}.arrow{{fill:{p['arrow']}}}")
    css = f"text{{font-family:{FONT}}}" + block(DARK if force_dark else LIGHT)
    if not force_dark:
        css += "@media (prefers-color-scheme:dark){" + block(DARK) + "}"
    return css


def pct(done: int, total: int) -> float:
    return 100.0 * done / total if total else 0.0


def bar(out, x, y, w, label, done, total, bold=False):
    """One row: label left, 'done / total  pct%' right, track and fill below."""
    weight = ' font-weight="700"' if bold else ""
    out.append(f'<text x="{x}" y="{y}" class="fg" font-size="13"{weight}>{escape(label)}</text>')
    out.append(f'<text x="{x + w}" y="{y}" class="mute" font-size="12" text-anchor="end">'
               f'{done:,} / {total:,}   <tspan class="fg" font-weight="700">'
               f'{pct(done, total):.1f}%</tspan></text>')
    out.append(f'<rect x="{x}" y="{y + 7}" width="{w}" height="8" rx="4" class="track"/>')
    fw = w * done / total if total else 0
    if fw > 0:
        out.append(f'<rect x="{x}" y="{y + 7}" width="{max(fw, 8):.1f}" height="8" rx="4" class="fill"/>')


def render(data: dict, dark: bool = False) -> str:
    out: list[str] = []
    y = PAD
    out.append(f'<text x="{PAD}" y="{y + 16}" class="fg" font-size="20" font-weight="700">'
               f'{escape(data["title"])}</text>')
    y += 40
    stages = data["stages"]
    for i, st in enumerate(stages):
        bars = st.get("bars", [])
        inner = 34  # title line
        if st.get("status"):
            inner += 22
        inner += 34 * len(bars)
        if st.get("total"):
            inner += 40
        if st.get("note"):
            inner += 22
        h = inner + 14
        out.append(f'<rect x="{BOX_X}" y="{y}" width="{BOX_W}" height="{h}" rx="8" class="box"/>')
        tx, ty = BOX_X + 16, y + 26
        out.append(f'<text x="{tx}" y="{ty}" class="fg" font-size="15" font-weight="700">'
                   f'{escape(st["title"])}</text>')
        ty += 10
        if st.get("status"):
            ty += 22
            out.append(f'<text x="{tx}" y="{ty - 4}" class="fg" font-size="13">{escape(st["status"])}</text>')
        bw = BOX_W - 32
        for b in bars:
            ty += 34
            bar(out, tx, ty - 8, bw, b["label"], b["done"], b["total"])
        if st.get("total"):
            ty += 40
            t = st["total"]
            bar(out, tx, ty - 8, bw, t["label"], t["done"], t["total"], bold=True)
        if st.get("note"):
            ty += 22
            out.append(f'<text x="{tx}" y="{ty - 2}" class="mute" font-size="12">{escape(st["note"])}</text>')
        y += h
        if i < len(stages) - 1:
            cx = W / 2
            out.append(f'<path d="M{cx - 7} {y + 6}H{cx + 7}L{cx} {y + 17}Z" class="arrow"/>')
            y += 24
    y += 26
    foot = f'{data["date"]} · revision {data["revision"]} · figures: docs/status.json'
    out.append(f'<text x="{PAD}" y="{y}" class="mute" font-size="11">{escape(foot)}</text>')
    H = y + PAD - 6
    title = escape(data["title"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'role="img" aria-label="{title}">\n<title>{title}</title>\n<style>{style(dark)}</style>\n'
            f'<rect width="{W}" height="{H}" rx="12" class="bg"/>\n' + "\n".join(out) + "\n</svg>\n")


def main(argv: list[str]) -> int:
    dark = "--dark" in argv
    args = [a for a in argv if a != "--dark"]
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8") as f:
        data = json.load(f)
    with open(args[1], "w", encoding="utf-8") as f:
        f.write(render(data, dark))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
