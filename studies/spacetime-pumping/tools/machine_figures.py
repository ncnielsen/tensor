#!/usr/bin/env python3
"""Figures of the pump ("the machine"), to scale, for the plan (TikZ) and the
website (SVG), from the geometry of simulation::pump::PumpProtocol:

  emitter j at R (cos phi_j, sin phi_j, z_j), phi_j = 2 pi j / N, firing along
  d_j = cos(theta) (-cos(a) r_hat + sin(a) phi_hat) + (+-) sin(theta) z_hat,
  sin(a) = b / R; shot n passes its emitter at t_n = n dt; the packet centre at
  time t is x_j + d_j (t - t_n). Tilted pumps: even emitters fire upwards, odd
  ones downwards, z_j = -+ R cos(a) tan(theta).

usage: python3 -I studies/spacetime-pumping/tools/machine_figures.py TEX_DIR SVG_DIR
writes TEX_DIR/fig_machine_{top,snapshots,tilt}.tex and
       SVG_DIR/machine_{top,snapshots,tilt}.svg
"""
import math
import sys

# baseline protocol (PumpProtocol::default) and the Phase D grid
N, R, B, DT, WIDTH = 4, 3.0, 1.0, 0.75, 0.8
TILT = 30.0  # degrees, the spin pump
SA = B / R
CA = math.sqrt(1 - SA * SA)
COLORS = {"ink": "1b2733", "soft": "4a5866", "faint": "c3ccd5", "blue": "2563a8", "orange": "d9822b", "red": "a12a0a", "green": "1e6b2d"}


def emitter(j, tilt=0.0):
    phi = 2 * math.pi * j / N
    rh, ph = (math.cos(phi), math.sin(phi)), (-math.sin(phi), math.cos(phi))
    st, ct = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    up = 1.0 if j % 2 == 0 else -1.0
    pos = (R * rh[0], R * rh[1], -up * R * CA * st / ct)
    d = (ct * (-CA * rh[0] + SA * ph[0]), ct * (-CA * rh[1] + SA * ph[1]), up * st)
    return pos, d


def packet(n, t, tilt=0.0):
    pos, d = emitter(n % N, tilt)
    s = t - n * DT
    return tuple(pos[k] + d[k] * s for k in range(3)), d


# ---------------------------------------------------------------- primitives
# Each panel: dict(bounds=(xmin, xmax, ymin, ymax), cm=TikZ cm per unit,
# px=SVG px per unit, col, row, title=(tex, html), items=[...]).
# Items: ("circle", cx, cy, r, style), ("line", [(x, y), ...], style),
# ("arc", cx, cy, r, a0_deg, a1_deg, style), ("rect", x0, y0, x1, y1, style),
# ("text", x, y, (tex, html), anchor, style). style: dict(color, width, dash,
# fill, opacity, arrow, size).


def S(**kw):
    return kw


# ---------------------------------------------------------------- figure 1
def fig_top():
    it = []
    it.append(("circle", 0, 0, R, S(color="soft", width=1.2)))
    it.append(("circle", 0, 0, B, S(color="soft", width=0.8, dash=True)))
    for j in range(N):
        pos, d = emitter(j)
        end = (pos[0] + d[0] * 2 * R * CA, pos[1] + d[1] * 2 * R * CA)
        mid = (pos[0] + d[0] * R * CA * 0.55, pos[1] + d[1] * R * CA * 0.55)
        it.append(("line", [(pos[0], pos[1]), end], S(color="blue", width=1.3)))
        it.append(("line", [(pos[0], pos[1]), mid], S(color="blue", width=1.3, arrow=True)))
        ca = (pos[0] + d[0] * R * CA, pos[1] + d[1] * R * CA)
        it.append(("circle", ca[0], ca[1], 0.07, S(color="blue", fill="blue")))
        e = 0.2
        it.append(("rect", pos[0] - e, pos[1] - e, pos[0] + e, pos[1] + e, S(color="ink", fill="ink")))
        lab = 1.45 if j % 2 == 0 else 1.17
        ox, oy = pos[0] / R * 0.62 * lab, pos[1] / R * 0.62 * lab
        anchor = {0: "w", 1: "s", 2: "e", 3: "n"}[j]
        t = j * DT
        it.append(("text", pos[0] + ox, pos[1] + oy, (rf"emitter {j}\\ $t={t:g}$", f"emitter {j}|t = {t:g}"), anchor, S(size="small")))
    # b and R
    pos0, d0 = emitter(0)
    ca0 = (pos0[0] + d0[0] * R * CA, pos0[1] + d0[1] * R * CA)
    it.append(("line", [(0, 0), ca0], S(color="ink", width=0.8)))
    it.append(("text", ca0[0] * 0.5 + 0.12, ca0[1] * 0.5 - 0.18, ("$b$", "b"), "w", S(size="small")))
    a = math.radians(225)
    it.append(("line", [(0, 0), (R * math.cos(a), R * math.sin(a))], S(color="soft", width=0.8)))
    it.append(("text", 1.5 * math.cos(a) - 0.1, 1.5 * math.sin(a) + 0.12, ("$R$", "R"), "e", S(size="small", color="soft")))
    # the z axis, out of the page
    it.append(("circle", 0, 0, 0.13, S(color="ink", width=0.8)))
    it.append(("circle", 0, 0, 0.035, S(color="ink", fill="ink")))
    # rotating firing pattern
    it.append(("arc", 0, 0, R + 1.05, 18, 72, S(color="orange", width=2.0, arrow=True)))
    it.append(("text", (R + 1.25) * math.cos(math.radians(45)), (R + 1.25) * math.sin(math.radians(45)),
               (r"firing order rotates\\one turn: $N\Delta t=3$", "firing order rotates|one turn: NΔt = 3"), "sw", S(size="small", color="orange")))
    return [dict(bounds=(-6.2, 6.6, -4.4, 4.9), cm=0.6, px=40, col=0, row=0, title=None, items=it), box_panel(1)]


# ---------------------------------------------------------------- figure 2
def snapshot_panel(t, col, row, title):
    it = [("circle", 0, 0, R, S(color="soft", width=0.9)),
          ("circle", 0, 0, 1.0, S(color="green", width=0.8, dash=True)),
          ("circle", 0, 0, 2.0, S(color="green", width=0.8, dash=True))]
    for j in range(N):
        pos, _ = emitter(j)
        e = 0.16
        it.append(("rect", pos[0] - e, pos[1] - e, pos[0] + e, pos[1] + e, S(color="ink", fill="ink")))
    for n in range(N):
        c, d = packet(n, t)
        if max(abs(c[0]), abs(c[1])) > 6.5:
            continue
        it.append(("circle", c[0], c[1], WIDTH, S(color="blue", fill="blue", opacity=0.22, width=0.8)))
        it.append(("line", [(c[0], c[1]), (c[0] + 1.15 * d[0], c[1] + 1.15 * d[1])], S(color="blue", width=1.2, arrow=True)))
        it.append(("text", c[0] - 0.35 * d[0], c[1] - 0.35 * d[1], (str(n), str(n)), "c", S(size="tiny", color="ink")))
    return dict(bounds=(-6.3, 6.3, -6.3, 6.3), cm=0.4, px=28, col=col, row=row, title=title, items=it)


def fig_snapshots():
    panels = [
        snapshot_panel(0.0, 0, 0, (r"$t=0$: starting data", "t = 0: starting data")),
        snapshot_panel(4.0, 1, 0, (r"$t=4$: overlap at the centre", "t = 4: overlap at the centre")),
        snapshot_panel(8.0, 2, 0, (r"$t=8$: flying apart", "t = 8: flying apart")),
    ]
    return panels


def box_panel(col):
    big = [("rect", -15, -15, 15, 15, S(color="ink", width=1.0)),
           ("circle", 0, 0, 8.0, S(color="red", width=0.9)),
           ("circle", 0, 0, 9.0, S(color="red", width=0.9)),
           ("circle", 0, 0, 9.5, S(color="soft", width=0.7, dash=True)),
           ("circle", 0, 0, R, S(color="soft", width=0.9)),
           ("circle", 0, 0, 2.0, S(color="green", width=0.8, dash=True)),
           ("text", 0, -11.8, (r"$\Psi_4$ spheres 8, 9", "Ψ₄ spheres 8, 9"), "c", S(size="tiny", color="red")),
           ("text", 0, 12.5, (r"box $\pm15$", "box ±15"), "c", S(size="tiny", color="ink")),
           ("text", 0, 4.6, ("ring", "ring"), "c", S(size="tiny", color="soft"))]
    return dict(bounds=(-16, 16, -16, 16), cm=0.165, px=11, col=col, row=0, title=("the whole simulated box", "the whole simulated box"), items=big)


# ---------------------------------------------------------------- figure 3
def tilt_panel(aligned, col):
    th = math.radians(TILT)
    h = R * CA * math.tan(th)
    L = 2 * R * CA  # horizontal length of a chord inside the ring
    it = [("line", [(-0.6, 0), (L + 0.9, 0)], S(color="soft", width=0.8, dash=True)),
          ("text", L + 0.9, 0.08, ("ring plane", "ring plane"), "s", S(size="tiny", color="soft")),
          ("line", [(R * CA, -2.4), (R * CA, 2.1)], S(color="faint", width=0.8)),
          ("text", R * CA, -2.5, (r"closest approach\\(distance $b$ from the axis)", "closest approach|(distance b from the axis)"), "n", S(size="tiny", color="soft"))]
    for up, colr in ((1, "blue"), (-1, "orange")):
        z0 = -up * h
        it.append(("line", [(0, z0), (L, -z0)], S(color=colr, width=1.3)))
        it.append(("line", [(0, z0), (0.45 * L, z0 + up * 0.45 * L * math.tan(th))], S(color=colr, width=1.3, arrow=True)))
        e = 0.17
        it.append(("rect", -e, z0 - e, e, z0 + e, S(color="ink", fill="ink")))
        lab = (r"even emitters fire up", "even emitters fire up") if up > 0 else (r"odd emitters fire down", "odd emitters fire down")
        it.append(("text", -0.35, z0, lab, "e", S(size="tiny", color=colr)))
        # spin arrows along the path: helicity +1 (spin along k) on upward
        # packets when aligned; the spin's z component is then + for both
        hel = (1 if up > 0 else -1) * (1 if aligned else -1)
        k = (math.cos(th), up * math.sin(th))
        for f in (0.17, 0.83):
            x, z = f * L, z0 + up * f * L * math.tan(th)
            sx, sz = hel * k[0] * 0.75, hel * k[1] * 0.75
            it.append(("line", [(x - 0.5 * sx, z - 0.5 * sz + 0.0), (x + 0.5 * sx, z + 0.5 * sz)], S(color="red", width=2.2, arrow=True)))
    sign = "+z" if aligned else "−z"
    title = ((r"spin aligned: every spin has $+z$", "spin aligned: every spin points to +z") if aligned
             else (r"spin anti-aligned: every spin has $-z$", "spin anti-aligned: every spin points to −z"))
    it.append(("text", L * 0.5, 2.25, (r"red: photon spin", "red: photon spin"), "s", S(size="tiny", color="red")))
    return dict(bounds=(-4.4, L + 1.6, -3.5, 2.9), cm=0.62, px=40, col=col, row=0, title=title, items=it)


def fig_tilt():
    return [tilt_panel(True, 0), tilt_panel(False, 1)]


# ---------------------------------------------------------------- renderers
def tikz(panels):
    out = []
    for c, v in COLORS.items():
        out.append(rf"\definecolor{{m{c}}}{{HTML}}{{{v.upper()}}}")
    for p in panels:
        x0, x1, y0, y1 = p["bounds"]
        out.append(r"\begin{tikzpicture}[x=%gcm,y=%gcm,>=Stealth]" % (p["cm"], p["cm"]))
        out.append(r"\useasboundingbox (%g,%g) rectangle (%g,%g);" % (x0, y0 - (1.2 / p["cm"] * 0.5 if p["title"] else 0), x1, y1))
        for item in p["items"]:
            out.append(tikz_item(item))
        if p["title"]:
            out.append(r"\node[font=\footnotesize, anchor=north] at (%g,%g) {%s};" % ((x0 + x1) / 2, y0, p["title"][0]))
        out.append(r"\end{tikzpicture}%")
        out.append(r"\hfill" if p is not panels[-1] else "")
    return "\n".join(out) + "\n"


def tikz_style(st):
    o = [f"draw=m{st.get('color', 'ink')}", f"line width={st.get('width', 0.8) * 0.75:.2f}pt"]
    if st.get("dash"):
        o.append("dashed")
    if st.get("fill"):
        o.append(f"fill=m{st['fill']}")
        if st.get("opacity"):
            o.append(f"fill opacity={st['opacity']}")
    if st.get("arrow"):
        o.append("->")
    return ",".join(o)


def tikz_item(item):
    kind = item[0]
    if kind == "circle":
        _, cx, cy, r, st = item
        return r"\draw[%s] (%.3f,%.3f) circle[radius=%.3f];" % (tikz_style(st), cx, cy, r)
    if kind == "line":
        _, pts, st = item
        return r"\draw[%s] %s;" % (tikz_style(st), " -- ".join("(%.3f,%.3f)" % p for p in pts))
    if kind == "arc":
        _, cx, cy, r, a0, a1, st = item
        sx, sy = cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0))
        return r"\draw[%s] (%.3f,%.3f) arc[start angle=%g,end angle=%g,radius=%.3f];" % (tikz_style(st), sx, sy, a0, a1, r)
    if kind == "rect":
        _, x0, y0, x1, y1, st = item
        return r"\draw[%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (tikz_style(st), x0, y0, x1, y1)
    if kind == "text":
        _, x, y, (tex, _), anchor, st = item
        anc = {"w": "west", "e": "east", "n": "north", "s": "south", "c": "center", "sw": "south west"}[anchor]
        size = {"small": r"\footnotesize", "tiny": r"\scriptsize"}[st.get("size", "small")]
        return r"\node[anchor=%s, align=center, font=%s, text=m%s, inner sep=1pt] at (%.3f,%.3f) {%s};" % (anc, size, st.get("color", "ink"), x, y, tex)
    raise ValueError(kind)


def svg(panels, title):
    # grid layout: panel widths per column, heights per row
    cols, rows = {}, {}
    for p in panels:
        x0, x1, y0, y1 = p["bounds"]
        cols[p["col"]] = max(cols.get(p["col"], 0), (x1 - x0) * p["px"])
        rows[p["row"]] = max(rows.get(p["row"], 0), (y1 - y0) * p["px"] + (24 if p["title"] else 0))
    gap = 14
    W = sum(cols.values()) + gap * (len(cols) - 1)
    H = sum(rows.values()) + gap * (len(rows) - 1)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" role="img" aria-label="{title}" font-family="system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif">',
           f"<title>{title}</title>",
           "<defs>" + "".join(
               f'<marker id="ah-{c}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#{v}"/></marker>'
               for c, v in COLORS.items()) + "</defs>"]
    for p in panels:
        ox = sum(cols[c] + gap for c in sorted(cols) if c < p["col"])
        oy = sum(rows[r] + gap for r in sorted(rows) if r < p["row"])
        x0, x1, y0, y1 = p["bounds"]
        s = p["px"]
        X = lambda x: ox + (x - x0) * s
        Y = lambda y: oy + (y1 - y) * s
        for item in p["items"]:
            out.append(svg_item(item, X, Y, s))
        if p["title"]:
            out.append(f'<text x="{X((x0 + x1) / 2):.1f}" y="{oy + (y1 - y0) * s + 16:.1f}" font-size="15" text-anchor="middle" fill="#{COLORS["ink"]}">{p["title"][1]}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def svg_style(st):
    c = COLORS[st.get("color", "ink")]
    o = f'stroke="#{c}" stroke-width="{st.get("width", 0.8) * 1.2:.2f}"'
    if st.get("dash"):
        o += ' stroke-dasharray="4 3"'
    if st.get("fill"):
        o += f' fill="#{COLORS[st["fill"]]}"'
        if st.get("opacity"):
            o += f' fill-opacity="{st["opacity"]}"'
    else:
        o += ' fill="none"'
    if st.get("arrow"):
        o += f' marker-end="url(#ah-{st.get("color", "ink")})"'
    return o


def svg_item(item, X, Y, s):
    kind = item[0]
    if kind == "circle":
        _, cx, cy, r, st = item
        return f'<circle cx="{X(cx):.1f}" cy="{Y(cy):.1f}" r="{r * s:.1f}" {svg_style(st)}/>'
    if kind == "line":
        _, pts, st = item
        return f'<polyline points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)}" {svg_style(st)}/>'
    if kind == "arc":
        _, cx, cy, r, a0, a1, st = item
        p0 = (X(cx + r * math.cos(math.radians(a0))), Y(cy + r * math.sin(math.radians(a0))))
        p1 = (X(cx + r * math.cos(math.radians(a1))), Y(cy + r * math.sin(math.radians(a1))))
        return f'<path d="M{p0[0]:.1f},{p0[1]:.1f} A{r * s:.1f},{r * s:.1f} 0 0 0 {p1[0]:.1f},{p1[1]:.1f}" {svg_style(st)}/>'
    if kind == "rect":
        _, x0, y0, x1, y1, st = item
        return f'<rect x="{X(x0):.1f}" y="{Y(y1):.1f}" width="{(x1 - x0) * s:.1f}" height="{(y1 - y0) * s:.1f}" {svg_style(st)}/>'
    if kind == "text":
        _, x, y, (_, html), anchor, st = item
        ta = {"w": "start", "e": "end", "n": "middle", "s": "middle", "c": "middle", "sw": "start"}[anchor]
        size = {"small": 15, "tiny": 13}[st.get("size", "small")]
        lines = html.split("|")
        # vertical placement of the block relative to (x, y)
        lh = size * 1.15
        if anchor == "n":
            top = Y(y) + size
        elif anchor in ("s", "sw"):
            top = Y(y) - lh * (len(lines) - 1) - 3
        else:
            top = Y(y) - lh * (len(lines) - 1) / 2 + size * 0.35
        col = COLORS[st.get("color", "ink")]
        return "".join(f'<text x="{X(x):.1f}" y="{top + i * lh:.1f}" font-size="{size}" text-anchor="{ta}" fill="#{col}">{ln}</text>' for i, ln in enumerate(lines))
    raise ValueError(kind)


def main():
    tex_dir, svg_dir = sys.argv[1:3]
    figs = {
        "top": (fig_top(), "The pump seen from above: four fixed emitters on a ring fire in turn along chords that miss the centre by b; right: the simulated box"),
        "snapshots": (fig_snapshots(), "Snapshots of the four light pulses at t = 0, 4 and 8"),
        "tilt": (fig_tilt(), "The out-of-plane spin pump seen side-on: spin aligned and anti-aligned"),
    }
    for name, (panels, title) in figs.items():
        open(f"{tex_dir}/fig_machine_{name}.tex", "w").write(tikz(panels))
        open(f"{svg_dir}/machine_{name}.svg", "w").write(svg(panels, title))
        print(f"wrote fig_machine_{name}.tex and machine_{name}.svg")


if __name__ == "__main__":
    main()
