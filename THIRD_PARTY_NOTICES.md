# Third-Party Notices

smappy's own source code and documentation are Copyright (c) 2026 smappy
contributors and licensed under the GNU General Public License, version 3 or (at
your option) any later version; `LICENSE` is its text.  Versions up to 0.7.21
were released under the BSD 3-Clause license and stay under it.

The copyright holders can also grant other terms for smappy's own code, for use
in products that are not released under the GPL (see the README).  That covers
only what is theirs: DECODE, below, is its authors', and the MIT parts keep
their notices whatever the terms.

## Vendored: COMET

`src/smappy/_comet/` is a copy of the parts of
[COMET](https://github.com/gpufit/Comet) 1.1.0 ("Cost-function Optimized Maximal
Overlap Drift EsTimation") that smappy's drift correction calls, Copyright (c)
2025 Lenny Reinkensmeier & Mark Bates, MIT licensed.
`src/smappy/_comet/LICENSE.txt` carries their notice and **ships inside every
wheel and source distribution**, which is what that licence asks for.

It is vendored rather than depended on because COMET publishes no distribution
on the Python package index -- the name `comet` there belongs to an unrelated
project -- and drift correction that only works from a git checkout is drift
correction almost nobody runs.  It is in the published package, so `pip install smappy-smlm` is all a user
needs: COMET's cost function is compiled with smappy's own C++ extensions
(`csrc/drift.hpp`) rather than with numba, so drift correction has no optional
dependency at all.

Only the modules the drift correction reaches are included.  COMET's CLI, batch
runner, utilities, its own test suite, its documentation, its IDL and CUDA/C++
bindings, and its CUDA and torch backends are not here; use upstream for those.
The changes to what is here are: absolute imports made relative, so the copy is
self-contained and cannot collide with an installed COMET; two imports made
lazy, so pandas and tkinter are needed only if COMET's own saving paths are
taken; and the CPU cost function moved from numba to smappy's own C++, keeping
upstream's function names and signatures so nothing else changed.  Each file says
all of this in its header.

**COMET is a published method, and smappy is not its author.**  Drift-corrected
files record it in the `/drift` group's attributes, so a result can be traced
back to the method that produced it.  If you publish work that used it, cite it
as `src/smappy/_comet/CITATION.cff` asks (Reinkensmeier and Bates,
bioRxiv 2026, [doi:10.64898/2026.03.27.714864](https://doi.org/10.64898/2026.03.27.714864)).

## Included: uipsf

`src/uipsf/` is uiPSF v2, a re-implementation in PyTorch of uiPSF (Liu et al.,
*Nat. Methods* 2024, [doi:10.1038/s41592-024-02282-x](https://doi.org/10.1038/s41592-024-02282-x)),
Copyright (c) 2026 uiPSF contributors, licensed as smappy is: GPL, version 3 or
any later version (BSD 3-Clause up to smappy 0.7.21).
`src/uipsf/LICENSE` is the licence's text and ships with it.  It needs PyTorch,
the extra `smappy-smlm[uipsf]`.

## Included: decode_smlm (DECODE, GPL-3.0)

`src/decode_smlm/` and `tests/decode_tests/` are a port of
[DECODE](https://github.com/TuragaLab/DECODE) v0.10.2 (Speiser, Müller et al., *Nat. Methods*
2021, [doi:10.1038/s41592-021-01236-x](https://doi.org/10.1038/s41592-021-01236-x)) to current
PyTorch, begun as verbatim copies of its modules and tests.  DECODE is licensed under the **GNU
General Public License, version 3**: `src/decode_smlm/LICENSE.txt` is its licence and
`src/decode_smlm/NOTICE.md` says which version, commit and authors.  The rest of
smappy is under the same licence, or any later version of it; these files stay under DECODE's, and
no other terms can be granted for them without DECODE's authors.  It needs PyTorch, the extra
`smappy-smlm[decode]`.

## Ported: Picasso (MIT)

Parts of SMAPpy's DNA-PAINT analysis are ports of algorithms of
[Picasso](https://github.com/jungmannlab/picasso) (Schnitzbauer et al.,
*Nat. Protoc.* 2017, [doi:10.1038/nprot.2017.024](https://doi.org/10.1038/nprot.2017.024)),
Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry, MIT licensed.  Nothing
of Picasso is imported or vendored: each algorithm is written again in SMAPpy's
modules, keeping Picasso's constants and decisions, and each module's docstring
names the Picasso functions it follows and says where it departs from them.
Picasso's licence is `src/smappy/data/licenses/picasso.txt`, which **ships
inside every wheel and source distribution**.  The ports, as of this writing:

* `smappy/binding_kinetics.py` -- pick kinetics, dark times, qPAINT and the
  clusterer's frame analysis (`postprocess.pick_kinetics`, `pick_properties`,
  `lib.fit_cum_exp`, `clusterer._frame_analysis`);
* `smappy/segmentation.py` -- *pick similar* (`postprocess.pick_similar`), as
  *Segment regions*' *like examples*;
* `smappy/plugins/clusters.py` -- the SMLM clusterer's local maxima
  (`clusterer._cluster`) and its frame analysis as a cluster filter;
* `smappy/molecules.py` -- RESI's cluster centres
  (`clusterer.find_cluster_centers`) and G5M (`g5m.py`: the constrained
  Gaussian mixture, its Sparrow test, BIC search, p-value and post-filter;
  itself derived from scikit-learn's GaussianMixture, BSD-3-Clause), as
  *Molecular mapping*;
* `smappy/spinna.py` -- SPINNA (`spinna.generate_N_structures`,
  `StructureSimulator`, `get_NN_dist`, `NND_score`, `SPINNA.fit_stoichiometry`,
  `fit_coarse_to_fine`, `_run_bootstrap`, `fit_le`, `get_le_from_props`), as
  *SPINNA*;
* `smappy/fiducials.py` -- drift from picked DNA origami
  (`postprocess.undrift_from_fiducials`, `_undrift_from_picked_coordinate`),
  as *Fiducials*' *markers* = structures, fitted with one spline and an
  offset per marker rather than averaged frame by frame;
* `smappy/group.py` -- binding-event cores (`postprocess.select_binding_event_cores`,
  Steen et al. 2024), as *Remove Localizations*' region *binding-event edges*;
* `smappy/io/picasso.py` -- Picasso's HDF5 localization files, read and
  written, a linked table's `len` and `n` and the metadata list kept (a
  file format, not code).

The plan is `docs/dna-paint.md`; each method's own paper is cited on its
plugin's page.

## Ported: BNP-Step (MIT)

`smappy/bnp_steps.py` is a port of the Gibbs sampler of
[BNP-Step](https://github.com/LabPresse/bnp-step) (Rojewski et al.,
*Biophys. J.* 2024, [doi:10.1016/j.bpj.2024.01.008](https://doi.org/10.1016/j.bpj.2024.01.008)),
Copyright (c) 2026 Pressé Lab, MIT licensed (LICENSE at 67c20ae): the same
model and conditional draws, written again over prefix sums and batched
over traces from the code at c8c6621 (the module's docstring says where it
departs).  Its licence is `src/smappy/data/licenses/bnp-step.txt`, which
**ships inside every wheel and source distribution**.

## Dependencies

Dependencies are separate works and remain subject to their own licenses. They
are installed from the Python package index; their source is not vendored here.
Exact versions are selected at install time, so distributors should preserve the
license files shipped in the installed distributions and review the notices for
the versions they distribute.

| Dependency | Use | Declared license |
| --- | --- | --- |
| NumPy | runtime | BSD 3-Clause |
| SciPy | runtime | BSD 3-Clause; binary distributions may include components under other compatible licenses |
| tifffile | runtime | BSD 3-Clause |
| h5py | runtime | BSD 3-Clause |
| PyYAML | runtime | MIT |
| threadpoolctl | runtime | BSD 3-Clause |
| PySide6-Essentials (Qt) | runtime | LGPL 3.0, or GPL 2.0 / 3.0 |
| pyqtgraph | runtime | MIT |
| ziamath, ziafont, latex2mathml | runtime | MIT |
| imageio-ffmpeg | runtime | BSD 2-Clause; the ffmpeg it ships is a separate program under its own licence |
| wgpu | runtime | BSD 2-Clause |
| PyTorch | optional `uipsf`, `decode` | BSD 3-Clause; binary distributions include components under other licenses |
| tqdm | optional `decode` | MPL 2.0 and MIT |
| Matplotlib | runtime | Matplotlib license (BSD-compatible, PSF-derived) |
| Pillow | optional `image` | MIT-CMU (HPND) |
| pybind11 | build only, and its headers are compiled into the extension modules | BSD 3-Clause |
| setuptools | build only | MIT |
| pytest | test only | MIT |
