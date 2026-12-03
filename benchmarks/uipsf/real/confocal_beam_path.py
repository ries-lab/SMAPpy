"""The PhaseFLUX confocal's beam path, unfolded: where the pupil and the image planes are, and their scales.

Excitation: laser - iris (45 mm before the SLM) - SLM - f250 - f500 - (scanner) - scan lens f100 - tube lens f200 -
objective f1.8 - sample.
Detection: sample - objective - tube lens - scan lens - (scanner, dichroic) - f75 - pinhole - f100 - f30 - APD.
Every pair of lenses is a 4f relay, so the planes alternate: pupil (P) - image (I) - pupil ...

Paraxial thin lenses, traced with the real focal lengths; only the drawn distances along the axis are compressed
(a focal length f is drawn ``30 + 4 sqrt(f)`` long), which keeps every ray a straight line between planes.
Two bundles: the beam of the point on the axis of the sample (orange), and of a point 3.6 µm off axis (blue),
the edge of what the APD sees, whose central ray crosses the axis in every pupil plane.

    python benchmarks/uipsf/real/confocal_beam_path.py OUT.png
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np

F_OBJ = 1.8          # mm
NA_OBJ = 1.45
IRIS_MM = 1.1        # the iris, in the SLM's plane (a pupil plane, ×4 to the back aperture)
IRIS_Z_MM = 45.0     # the iris before the SLM, in the collimated beam (the fits: +45 mm)
FIELD_MM = 0.0036    # the off-axis sample point: the edge of the APD's field (Ø 7.2 µm)
P, I = "tab:green", "tab:purple"

EXC = [("f250", 250.0), ("f500", 500.0), ("scan lens\nf100", 100.0), ("tube lens\nf200", 200.0),
       ("objective\nf1.8", F_OBJ)]
EXC_PLANES = ["SLM\n(P)", "image\n(I)", "scanner\n(P)", "image\n(I)", "BFP\n(P)", "sample\n(I)"]
DET = [("objective\nf1.8", F_OBJ), ("tube lens\nf200", 200.0), ("scan lens\nf100", 100.0), ("f75", 75.0),
       ("f100", 100.0), ("f30", 30.0)]
DET_PLANES = ["sample\n(I)", "BFP\n(P)", "image\n(I)", "scanner,\ndichroic (P)", "pinhole\n(I)", "(P)", "APD\n(I)"]


def drawn(f):
    """The length a focal length is drawn: compressed, and the objective still wide enough to label."""
    return 30 + 4 * np.sqrt(f)


def chain(elements, y0, u0, kick=None):
    """Heights at every plane and lens: the first plane is the front focus of the first lens, each pair 4f.
    ``kick`` (k, du): the ray turned by du at the k-th plane (the scanner)."""
    xs, ys = [0.0], [y0]
    y, u, x = y0, u0, 0.0
    for k, (_label, f) in enumerate(elements):
        if kick is not None and kick[0] == k:
            u = u + kick[1]
        y, x = y + u * f, x + drawn(f)          # front focus to the lens
        xs.append(x)
        ys.append(y)
        u = u - y / f
        y, x = y + u * f, x + drawn(f)          # the lens to its back focus
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def draw(ax, elements, planes, rays, title, iris=None):
    xs, top = None, 0.0
    for ray in rays:
        (y0, u0), colour, style = ray[:3]
        kick = ray[3] if len(ray) > 3 else None
        xs, ys = chain(elements, y0, u0, kick)
        ax.plot(xs, ys, color=colour, lw=1.2, ls=style)
        top = max(top, np.abs(ys).max() * 1.1)
    for k, x in enumerate(xs):
        if k % 2 == 1:                          # a lens
            ax.annotate("", (x, top), (x, -top), arrowprops=dict(arrowstyle="<->", lw=1.6, color="0.25"))
            ax.text(x, top * 1.05, elements[k // 2][0], ha="center", va="bottom", fontsize=8.5)
        else:                                   # a plane: every focus
            name = planes[k // 2]
            c = P if "(P)" in name else I
            ax.plot([x, x], [-top, top], color=c, lw=0.8, ls="--")
            ax.text(x, -top * 1.05, name, ha="center", va="top", fontsize=8, color=c)
    x0 = -12
    if iris is not None:                        # the iris in the collimated beam before the SLM
        d_mm, r_mm, beam_mm = iris
        xi = -drawn(d_mm)
        xl = xi - 45
        for sgn in (-1, 1):
            ax.plot([xl, xi], [sgn * beam_mm, sgn * beam_mm], color="0.6", lw=1.0)      # the laser, wider
            ax.plot([xi, 0], [sgn * r_mm, sgn * r_mm], color="tab:orange", lw=1.2)      # what passes
            ax.plot([xi, xi], [sgn * r_mm, sgn * top * 0.55], color="k", lw=3.0)        # the iris's blades
        ax.plot([xl, 0], [0, 0], color="tab:orange", lw=1.2, ls=":")
        ax.text(xi, top * 0.62, f"iris Ø {2 * r_mm:.1f} mm\n{d_mm:.0f} mm before\nthe SLM", ha="center",
                va="bottom", fontsize=8)
        ax.text(xl, -top * 1.05, "laser,\ncollimated", ha="left", va="top", fontsize=8, color="0.4")
        x0 = xl - 8
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_ylim(-top * 1.55, top * 1.45)
    ax.set_xlim(x0, xs[-1] + 12)
    ax.set_ylabel("height, mm")
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, linespacing=1.5)


def main(out):
    # excitation: the beam the iris lets through, collimated onto the SLM; the scanner (plane 2, behind f500)
    # turns it to reach a point FIELD_MM off axis -- before the scanner every beam is on the axis
    r_slm = IRIS_MM / 2
    kick = (2, -2 * FIELD_MM / F_OBJ)            # the scanner's angle: ×2 to the BFP, then f_obj
    exc = [((r, 0.0), "tab:blue", "-", kick) for r in (-r_slm, r_slm)] + [((0.0, 0.0), "tab:blue", ":", kick)] + \
          [((r, 0.0), "tab:orange", "-") for r in (-r_slm, r_slm)] + [((0.0, 0.0), "tab:orange", ":")]
    # detection: the objective's full aperture, from the focus and from the point FIELD_MM off axis
    r_bfp = F_OBJ * NA_OBJ
    u_full = r_bfp / F_OBJ
    det = [((0.0, s * u_full), "tab:orange", "-") for s in (-1, 1)] + [((0.0, 0.0), "tab:orange", ":")] + \
          [((FIELD_MM, s * u_full), "tab:blue", "-") for s in (-1, 1)] + [((FIELD_MM, 0.0), "tab:blue", ":")]

    na_exc = IRIS_MM / 2 * 4 / F_OBJ
    fig, axs = plt.subplots(2, 1, figsize=(11.5, 8.0))
    draw(axs[0], EXC, EXC_PLANES, exc,
         "Excitation: SLM → sample.   SLM → back focal plane (BFP) ×4 = (500/250)·(200/100)\n"
         f"iris Ø {IRIS_MM} mm ({IRIS_Z_MM:.0f} mm before the SLM) → Ø {IRIS_MM * 4:.1f} mm at the BFP → "
         f"NA {na_exc:.2f};   "
         f"the full back aperture (Ø {2 * r_bfp:.2f} mm, NA 1.45) is Ø {2 * r_bfp / 4:.2f} mm at the SLM",
         iris=(IRIS_Z_MM, IRIS_MM / 2, 0.8))
    draw(axs[1], DET, DET_PLANES, det,
         "Detection: sample → APD.   sample → pinhole ×83.3 = (200/1.8)·(75/100);   pinhole → APD ×0.3 = 30/100;"
         "   sample → APD ×25\n"
         "APD Ø 180 µm = Ø 600 µm at the pinhole (open, 2 mm) = Ø 7.2 µm in the sample;   "
         "1 µm in the sample = 83 µm at the pinhole = 25 µm at the APD")
    fig.text(0.01, 0.005,
             "Unfolded, thin lenses, every pair a 4f relay. Distances along the axis compressed; heights to scale. "
             "The iris's shadow (Fresnel fringes on the SLM, Fresnel number ≈ 10) is not drawn: rays only.\n"
             "Orange: the beam of the point on axis (solid: its edge, dotted: its centre). Blue: a point 3.6 µm "
             "off axis in the sample, the edge of the APD's field;\nin the excitation the scanner turns the beam "
             "there, before the scanner every beam is on the axis.\n"
             "Green: pupil planes (P), where the off-axis beam's centre crosses the axis; purple: image planes (I), "
             "where each beam comes to a point.",
             fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(out, dpi=160)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "beam_path.png")
