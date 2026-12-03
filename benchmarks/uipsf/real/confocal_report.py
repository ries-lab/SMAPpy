"""One PDF per scanned bead: a page of observations and key numbers, then the fit's figures, each with a line on
what to look at.  Reads what `confocal_gauss_stack.py` wrote with ``--figures`` and ``--out`` and a JSON file of
observations written by hand, ``{tag: {"title", "about", "observations": [..], "figures": {kind: caption}}}``.

    python benchmarks/uipsf/real/confocal_report.py REPORT_DIR

``REPORT_DIR`` holds ``fits.jsonl``, ``figures/<tag>_{planes,tilt,pupil}.png`` and ``observations.json``; the
PDFs are written beside them as ``<tag>.pdf``.  Uncertainties are Poisson's from the Hessian (`correlations`): the
data's noise is about twice Poisson's, so they are a floor, and the spread between models is larger still.
"""
from __future__ import annotations

import json
import os
import sys
import textwrap

import numpy as np

#: the objective's back-aperture radius, mm: f × NA = 1.8 mm × 1.45 (100x/1.45, the user's, 2026-12-03)
PUPIL_MM = 1.8 * 1.45
GRID_MARGIN = 1.51 / 1.50        # uipsf.model.pupil's: the learnt NA's upper bound is 1.45 times it
NA_LO = 0.5
#: the excitation relays: SLM -> f250 -> f500 (the scanner's plane, ×2) -> scan lens f100 -> tube lens f200 (the
#: back aperture, ×4 from the SLM)
SLM_TO_BFP = 4.0
SLM_TO_SCANNER = 2.0


def last_rows(path):
    rows = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows[r["file"]] = r
    return rows


def sigmoid_sd(value, lo, hi, sd_coord):
    """σ of a value lo + (hi − lo)·sigmoid(c) from σ of c."""
    s = (value - lo) / (hi - lo)
    return sd_coord * (hi - lo) * s * (1 - s)


def overfilled(r) -> bool:
    """The iris held open and centred: the objective's aperture cuts the beam, the fill's centre places it."""
    return any(h.startswith("iris_centre") for h in r.get("hold", []))


def key_numbers(r) -> list[tuple[str, str]]:
    """(what, value) rows for the first page: the essentials, in plain words."""
    sd = r.get("std", {})

    def pm(x, s, fmt):
        sfmt = fmt.lstrip("+")
        if s and s < 0.001:
            sfmt = ".4f"
        return f"{x:{fmt}} ± {s:{sfmt}}" if s else f"{x:{fmt}}"
    na_sd = sigmoid_sd(r["na"], NA_LO, 1.45 * GRID_MARGIN, sd.get("na", 0.0))
    lit = r["lit"]
    big = sorted(lit["modes_waves"].items(), key=lambda kv: -abs(kv[1]))[:3]
    out = [("Fit quality: ½ deviance per scan position (1 = Poisson noise)", f"{r['half_deviance'] / r['pixels']:.2f}"),
           (("Excitation NA: the objective's aperture (overfilled)", "1.45") if overfilled(r) else
            ("Excitation NA (set by the iris)", pm(r["na"], na_sd, ".3f"))),
           ("Aberrations over the lit pupil", f"{lit['rms_waves']:.3f} waves RMS ({lit['rms_waves'] * 640:.0f} nm), "
            f"Strehl {lit['strehl']:.2f};  largest: " + ", ".join(f"{k} {v:+.3f}" for k, v in big))]
    out += alignment(r)
    m = r.get("mask_params") or {}
    if r["mask"] == "top-hat":
        rad_sd = sigmoid_sd(m["radius"], 0.2, 0.98, sd.get("m_radius", 0.0))
        out += [("Top-hat radius (objective pupil radii)",
                 f"{pm(m['radius'], rad_sd, '.3f')} = {m['radius'] * 1.45 / r['na']:.2f} of the lit radius "
                 "(design 0.71)"),
                ("Top-hat phase step", f"{pm(m['alpha'], sd.get('m_alpha', 0), '.3f')} π")]
    elif r["mask"] == "half-moon":
        out += [("Phase step: size, direction (0° = along the scan's x)",
                 f"{m['alpha']:.2f} π,  {np.degrees(m['rotation']):+.1f}°")]
    t = r.get("tilt")
    if t:
        on = t.get("beam on axis")
        def three(i):
            return f"{t['data'][i]:+.0f} / {t['model'][i]:+.0f}" + (f" / {on[i]:+.0f}" if on else "")
        out.append(("Tilt of the focus (the core's centre), nm per µm of z: data / model / beam put on the axis",
                    f"x {three(0)}\ny {three(1)}" + ("  (curved: two lobes)" if r["mask"] == "half-moon" else "")))
    out.append((f"APD offset at the APD (x, y; µm); it acts as a {r['apd_um']:.0f} µm disc",
                f"{r['pinhole_offset_nm'][0] * r['pinhole_mag'] / 1000:+.0f},  "
                f"{r['pinhole_offset_nm'][1] * r['pinhole_mag'] / 1000:+.0f}"))
    return out


def offset(r, a, b=None):
    """(value, σ) per axis of centre ``a`` minus centre ``b`` (names of `correlations` rows, e.g. "iris_centre"),
    or of ``a`` alone: in objective pupil radii, σ from the fit's covariance with the two centres' correlation."""
    sd, cor = r.get("std", {}), r.get("correlations", {})
    if a == "fill_centre":
        return [(float(r["fill_centre"][i]), float(sd.get(f"centre[{i}]", 0.0))) for i in range(2)]
    va = np.array(r["iris_centre"] if a == "iris_centre" else r["mask_params"]["centre"])
    vb = np.zeros(2) if b is None else np.array(r["mask_params"]["centre"] if b == "m_centre" else r["iris_centre"])
    out = []
    for i in range(2):
        na, nb = f"{a}[{i}]", f"{b}[{i}]"
        s2 = sd.get(na, 0.0) ** 2
        if b is not None:
            rho = cor.get(na, {}).get(nb, 0.0)
            s2 += sd.get(nb, 0.0) ** 2 - 2 * rho * sd.get(na, 0.0) * sd.get(nb, 0.0)
        out.append((float(va[i] - vb[i]), float(np.sqrt(max(s2, 0.0)))))
    return out


def alignment(r) -> list[tuple[str, str]]:
    """Where the beam sits: the iris against the objective's axis, and the SLM pattern against the iris; in µm at
    the back aperture (1 pupil radius = 2.61 mm) and at the SLM (÷ 4)."""
    def fmt(o):
        lines = []
        for plane, scale in (("back aperture", 1.0), ("SLM", 1 / SLM_TO_BFP)):
            um = PUPIL_MM * 1000 * scale
            lines.append(",  ".join(f"{v * um:+.0f} ± {max(s * um, 1):.0f}" for v, s in o) + f"  (at the {plane})")
        return "\n".join(lines)
    if overfilled(r) and not r.get("fill_centre"):
        return []                                # a flat beam filling the aperture: nothing places it
    if overfilled(r):
        return [("The Gaussian beam's centre vs the objective's axis (x, y; µm)", fmt(offset(r, "fill_centre")))]
    rows = [("Iris (the beam) vs the objective's axis (x, y; µm)", fmt(offset(r, "iris_centre")))]
    if r["mask"] != "none":
        rows.append(("SLM pattern vs the iris (x, y; µm)", fmt(offset(r, "m_centre", "iris_centre"))))
    return rows


def page_pupil_map(pdf, r, title):
    """Left: the pupil to scale -- the objective's aperture (NA 1.45), the iris, the SLM pattern.  Right: their
    centres alone, zoomed, in µm at the back aperture, with their uncertainties; no circles, which a zoom of the
    centres would misplace."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.96, title, fontsize=13, weight="bold", va="top")
    cap = ("Left, to scale: the objective's back aperture (grey, NA 1.45, 5.2 mm across), the iris that sets the beam "
           "(orange) and the SLM pattern (blue). Right: the centres alone, zoomed, in µm at the back aperture "
           "(bottom, left axes) and at the SLM (top, right axes; ÷ 4; after the f250-f500 relay, at the scanner, "
           "÷ 2) (error bars: Poisson, a lower bound). The distance of the orange dot from the cross is how far "
           "off axis the beam enters the objective.")
    yy = 0.915
    for line in textwrap.wrap(cap, 150):
        fig.text(0.04, yy, line, fontsize=9.5, va="top")
        yy -= 0.024
    over = overfilled(r)
    ic = np.array(r["fill_centre"] if over else r["iris_centre"])
    mc = np.array(r["mask_params"]["centre"]) if r["mask"] != "none" else None

    ax = fig.add_axes([0.05, 0.07, 0.42, 0.75])
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec="0.5", lw=2))
    ax.plot([-1.1, 1.1], [0, 0], c="0.8", lw=0.8)
    ax.plot([0, 0], [-1.1, 1.1], c="0.8", lw=0.8)
    if over:                                     # the beam's 1/e field radius about its centre, the aperture cuts it
        ax.add_patch(Circle((0, 0), 1.0, fill=True, fc=(1, 0.6, 0.2, 0.15), ec="none"))
        ax.add_patch(Circle(tuple(ic), r["fill"], fill=False, ec="C1", lw=2, ls=":"))
    else:
        ax.add_patch(Circle(tuple(ic), r["na"] / 1.45, fill=True, fc=(1, 0.6, 0.2, 0.15), ec="C1", lw=2))
    if mc is not None:
        m = r["mask_params"]
        if r["mask"] == "top-hat":
            ax.add_patch(Circle(tuple(mc), m["radius"], fill=False, ec="C0", lw=2, ls="--"))
        else:
            d = np.array([np.cos(m["rotation"]), np.sin(m["rotation"])])
            ax.plot(*(np.stack([mc - 1.2 * d, mc + 1.2 * d]).T), c="C0", lw=2, ls="--")
    ax.plot(0, 0, "+", c="0.4", ms=14, mew=2)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xlabel("pupil x (objective pupil radii)")
    ax.set_ylabel("pupil y")
    ax.set_title("to scale", fontsize=10)

    ax = fig.add_axes([0.55, 0.07, 0.40, 0.75])
    um = PUPIL_MM * 1000
    pts = [("objective axis", np.zeros(2), (0.0, 0.0), "0.4", "+")]
    pts.append(("Gaussian beam's centre" if over else "iris centre", ic * um,
                tuple(s * um for _, s in offset(r, "fill_centre" if over else "iris_centre")), "C1", "o"))
    if mc is not None:
        name = "SLM pattern centre" if r["mask"] == "top-hat" else "SLM step line (y only)"
        pts.append((name, mc * um, tuple(s * um for _, s in offset(r, "m_centre")), "C0", "s"))
    for name, c, e, col, mk in pts:
        if mk == "+":
            ax.plot(*c, mk, c=col, ms=16, mew=2, label=name)
        else:
            ax.errorbar(c[0], c[1], xerr=e[0], yerr=e[1], fmt=mk, c=col, ms=9, capsize=3, label=name)
    span = max(60.0, 1.35 * max(np.abs(np.concatenate([p[1] for p in pts])).max(), 1))
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal")
    ax.axhline(0, c="0.85", lw=0.8)
    ax.axvline(0, c="0.85", lw=0.8)
    ax.set_xlabel("x at the back aperture, µm")
    ax.set_ylabel("y at the back aperture, µm")
    ax.set_title("the centres, zoomed", fontsize=10, pad=28)
    k = SLM_TO_BFP
    sx = ax.secondary_xaxis("top", functions=(lambda x: x / k, lambda x: x * k))
    sx.set_xlabel("x at the SLM, µm", fontsize=9)
    sy = ax.secondary_yaxis("right", functions=(lambda y: y / k, lambda y: y * k))
    sy.set_ylabel("y at the SLM, µm", fontsize=9)
    ax.legend(fontsize=8.5, loc="lower left")
    pdf.savefig(fig)
    plt.close(fig)


def page_text(pdf, info, r):
    """The title, what was measured, the observations and the key numbers, onto as many A4 pages as they need."""
    import matplotlib.pyplot as plt
    state = {"fig": plt.figure(figsize=(8.27, 11.69)), "y": 0.95}

    def room(h):
        """A new page when ``h`` (figure fraction) no longer fits above the bottom margin."""
        if state["y"] - h < 0.05:
            pdf.savefig(state["fig"])
            plt.close(state["fig"])
            state["fig"], state["y"] = plt.figure(figsize=(8.27, 11.69)), 0.95

    def line_h(size):
        return size / 72 / 11.69 * 1.35

    def put(text, size=10, weight="normal", width=95, gap=0.006, x=0.07):
        for line in textwrap.wrap(text, width) or [""]:
            room(line_h(size))
            state["fig"].text(x, state["y"], line, fontsize=size, weight=weight, va="top")
            state["y"] -= line_h(size)
        state["y"] -= gap

    put(info["title"], 16, "bold", width=60, gap=0.004)
    put(r["file"], 8.5, width=120)
    put(info["about"], 9.5, width=105, gap=0.02)
    put("In short", 12, "bold")
    for obs in info["observations"]:
        lines = textwrap.wrap(obs, 98)
        room(len(lines) * line_h(10))
        for k, line in enumerate(lines):
            state["fig"].text(0.07, state["y"], "•" if k == 0 else "", fontsize=10, va="top")
            state["fig"].text(0.095, state["y"], line, fontsize=10, va="top")
            state["y"] -= line_h(10)
        state["y"] -= 0.006
    state["y"] -= 0.012
    room(0.08)
    put("Key numbers", 12, "bold")
    for what, value in key_numbers(r):
        w = textwrap.wrap(what, 52)
        v = [x for part in value.split("\n") for x in textwrap.wrap(part, 44)]
        n = max(len(w), len(v))
        room(n * line_h(8.8))
        for k in range(n):
            if k < len(w):
                state["fig"].text(0.07, state["y"], w[k], fontsize=8.8, va="top", color="0.25")
            if k < len(v):
                state["fig"].text(0.56, state["y"], v[k], fontsize=8.8, va="top")
            state["y"] -= line_h(8.8)
        state["y"] -= 0.005
    state["y"] -= 0.012
    put("±: Poisson uncertainty, a lower bound (the data are about 2× noisier than Poisson).", 8, width=125)
    put(f"Distances: the back aperture is ×{SLM_TO_BFP:.0f} the SLM (f500/f250 · f200/f100); after the SLM's own "
        f"relay (f250, f500: the scanner's plane) ×{SLM_TO_SCANNER:.0f}, so a shift there is twice the SLM's and half "
        "the back aperture's.", 8, width=125)
    put(info.get("model", ""), 8, width=125)
    pdf.savefig(state["fig"])
    plt.close(state["fig"])


def trimmed(img, pad=10):
    """The image without its white margins (matplotlib's PNGs keep generous ones)."""
    ink = (img[..., :3] < 0.97).any(axis=2)
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, img.shape[1])
    return img[r0:r1, c0:c1]


def page_figure(pdf, pngs, caption, title):
    """One page: the title, the caption and the PNGs below each other, scaled alike to fit."""
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    pngs = [pngs] if isinstance(pngs, str) else pngs
    imgs = [trimmed(mpimg.imread(p)) for p in pngs]
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.96, title, fontsize=13, weight="bold", va="top")
    yy = 0.915
    for line in textwrap.wrap(caption, 150):
        fig.text(0.04, yy, line, fontsize=9.5, va="top")
        yy -= 0.024
    top = yy - 0.01
    box_w, box_h, gap = 0.94, top - 0.03, 0.02
    # every image at the same width w (figure fraction): its height w * aspect; shrink w until all fit
    aspects = [(im.shape[0] / im.shape[1]) * (11.69 / 8.27) for im in imgs]
    w = min(box_w, (box_h - gap * (len(imgs) - 1)) / sum(aspects))
    y = top
    for im, a in zip(imgs, aspects, strict=True):
        ax = fig.add_axes([0.03 + (box_w - w) / 2, y - w * a, w, w * a])
        ax.imshow(im)
        ax.axis("off")
        y -= w * a + gap
    pdf.savefig(fig)
    plt.close(fig)


FIGURES = ((("planes", "sections"), "The data against the model: planes and side views"),
           ("tilt", "The tilt of the focus, and what causes it"),
           ("pupil", "The excitation pupil and its aberrations"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    root = sys.argv[1]
    rows = last_rows(os.path.join(root, "fits.jsonl"))
    with open(os.path.join(root, "observations.json")) as f:
        obs = json.load(f)
    for tag, info in obs.items():
        r = rows[info["file"]]
        out = os.path.join(root, f"{tag}.pdf")
        with PdfPages(out) as pdf:
            page_text(pdf, info, r)
            if not (overfilled(r) and not r.get("fill_centre")):
                page_pupil_map(pdf, r, "Where the beam sits in the objective's pupil")
            for kind, title in FIGURES:
                kinds = (kind,) if isinstance(kind, str) else kind
                pngs = [os.path.join(root, "figures", f"{tag}_{k}.png") for k in kinds]
                page_figure(pdf, pngs, info["figures"][kinds[0]], title)
        print(out)


if __name__ == "__main__":
    main()
