import numpy as np
from scipy.ndimage import map_coordinates

def line_of(w, extend=8.0):
    p = w[:, 1:3]; c = p.mean(0)
    u = np.linalg.svd(p - c)[2][0]
    s = (p - c) @ u
    if np.corrcoef(w[:, 0], s)[0, 1] < 0: u = -u; s = -s
    return c, u, s.min() - extend, s.max() + extend

def kymograph(stack, c, u, s0, s1, f0, f1, width=1):
    """intensity along the line c + s u (px), frames f0..f1-1, averaged over +-width px across"""
    s = np.arange(s0, s1, 0.5); nrm = np.array([-u[1], u[0]])
    out = []
    for f in range(max(f0, 0), min(f1, len(stack))):
        vals = [map_coordinates(stack[f], [c[1] + s * u[1] + o * nrm[1], c[0] + s * u[0] + o * nrm[0]], order=1)
                for o in np.arange(-width, width + 1)]
        out.append(np.mean(vals, 0))
    return np.array(out), s
