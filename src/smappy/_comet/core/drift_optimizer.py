# Vendored from COMET 1.1.0 -- https://github.com/gpufit/Comet
# Copyright (c) 2025 Lenny Reinkensmeier & Mark Bates, MIT licensed: see
# LICENSE.txt beside this file, which travels with every copy.
# Upstream path: comet/core/drift_optimizer.py
#
# Changed here: absolute ``comet.`` imports are relative, so this copy is
# self-contained and cannot collide with an installed COMET.
# The cost-function fast paths (``cpu_wrapper_chunked_fast``,
# ``cpu_wrapper_chunked_approx``) are additions for smappy's drift
# correction; everything upstream provides behaves as it does upstream.
# The CUDA and torch backends are not vendored (removed 2026-10): the compiled
# CPU kernel is the only one, and `mode` is "cpu" or "cpu_qc".
# ``io_utils`` and ``_dialogs`` are imported inside the functions that use
# them rather than at module level, so pandas and tkinter are needed only
# if those saving paths are actually taken.

import warnings

import h5py
import numpy as np
from scipy.ndimage import convolve
from scipy.optimize import minimize
from .pair_indices import pair_indices_kdtree

from .pair_indices import estimate_pairs
from .qc_utils import flag_flawed_segments, plot_q_with_baseline

from .segmenter import segmentation_wrapper
from .cpu_wrapper import cpu_wrapper_chunked, cpu_wrapper_chunked_qc


# smappy: these three reach for tkinter and pandas, which the fit itself never
# needs.  Importing them where they are used keeps a headless install working.
# smappy: matplotlib is imported where it is used rather than at module level.
# Every use is a diagnostic plot behind a flag, and importing it up here made a
# drift correction -- which draws nothing -- depend on a plotting library.
class _LazyPyplot:
    def __getattr__(self, name):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "this draws a diagnostic plot, which needs matplotlib: "
                "pip install smappy-smlm[drift]. The drift correction itself "
                "does not need it.") from None
        return getattr(plt, name)


plt = _LazyPyplot()


def _ask_save_filename(*args, **kwargs):
    from ._dialogs import ask_save_filename
    return ask_save_filename(*args, **kwargs)


def _save_dataset_as_ms_h5(*args, **kwargs):
    from .io_utils import save_dataset_as_ms_h5
    return save_dataset_as_ms_h5(*args, **kwargs)


def _save_drift_correction_details(*args, **kwargs):
    from .io_utils import save_drift_correction_details
    return save_drift_correction_details(*args, **kwargs)


# --- smappy ----------------------------------------------------------------
# Two knobs, so the CPU path can be changed from outside without changing what
# this module does by default: the values below reproduce upstream COMET
# exactly.  smappy sets them (see SMAPpy/src/smappy/drift.py and docs/drift.md):
# `cpu_wrapper_chunked_fast` drops the per-call array conversions, and a looser
# `ftol` cuts the number of cost evaluations by ~2.7x for a sub-nm change in the
# estimated drift.
CPU_WRAPPER = cpu_wrapper_chunked
LBFGSB_OPTIONS = {'gtol': 1E-5, 'ftol': 1E3 * np.finfo(float).eps, 'maxls': 40}
# Options for the coarse sigma steps -- those still above the target sigma,
# which only have to land the estimate in the right basin for the next step to
# refine.  None means "same as LBFGSB_OPTIONS", i.e. upstream behaviour.
LBFGSB_OPTIONS_COARSE = None
# The quality-control result of the last run, for callers that want to know
# which time windows were discarded rather than only getting a curve back.
LAST_QUALITY_CONTROL = None
# Which segments quality control discards.  Upstream's rule is the default; see
# `flag_flawed_segments_by_lift` in qc_utils for why smappy replaces it.
FLAG_SEGMENTS = flag_flawed_segments
# ----------------------------------------------------------------------------
from .interpolation import interpolate_drift
import time



def _log(enabled, message):
    """Print progress only when the caller asked for it.

    COMET is used as a library as well as from the CLI, so per-iteration
    progress must stay opt-in rather than being written to stdout regardless.
    """
    if enabled:
        print(message)


def comet_run_kd(dataset, segmentation_mode, segmentation_var, max_locs_per_segment=None,
                 initial_sigma_nm=None, gt_drift=None, display=False, return_corrected_locs=False,
                 max_drift_nm=300, target_sigma_nm=1, boxcar_width=1, drift_max_bound_factor=2,
                 save_corrected_locs=False, save_filepath=None, save_intermediate_results=False,
                 save_correction_details=False, pixelsize_nm=160.0, pixelsize_z_nm=None,
                 interpolation_method='cubic', mode=None, min_max_frames=None,
                 pair_indices_safety_check=False, interactive=False, z_factor=1.0,
                 axial_max_drift_nm=None):
    """
        Run COMET drift correction end-to-end.

        Pipeline: temporal segmentation -> KD-tree neighbor pairs -> cost optimization (L-BFGS-B)
        -> optional temporal smoothing -> spline interpolation to per-frame drift -> (optional) subtract drift.

        Parameters
        ----------
        dataset : ndarray of shape (N, 4)
            Localization array with columns [x_nm, y_nm, z_nm, frame]. Units in nm; frame is int.
            For 2D CSVs, insert a zero z column to get (N, 4).
        segmentation_mode : {0, 1, 2}
            Temporal segmentation mode:
            0 = number of windows (choose S directly),
            1 = localizations per window (accumulate frames until >= X locs),
            2 = fixed frame window size (default).
        segmentation_var : int
            Mode-dependent value (S, locs per window, or frames per window).
        initial_sigma_nm : float, default=100
            Initial Gaussian length scale for the overlap kernel (coarse scale).
        target_sigma_nm : float, default=1
            Target (final) Gaussian length scale for fine refinement.
        max_drift_nm : float or None, default=None
            Pair radius in nm used for neighbor search. If None, uses 3 * initial_sigma_nm.
        drift_max_bound_factor : float, default=1.0
            Multiplicative factor for L-BFGS-B box bounds around +-max_drift.
        boxcar_width : int, default=1
            Temporal smoothing width (segments) applied to the estimated drift between optimizer steps.
        interpolation_method : {"cubic", "catmull-rom"}, default="cubic"
            Spline used to convert per-segment drift to per-frame drift.
        max_locs_per_segment : int or None, default=None
            Optional downsampling cap per segment (to control memory/time).
        mode : str or None, default=None, options={"cpu", "cpu_qc"}
            "cpu_qc" adds quality control.  smappy: upstream's CUDA and torch
            backends are not vendored -- the compiled CPU kernel is the only
            one, and None means it.
        return_corrected_locs : bool, default=False
            If True, also return drift-corrected localizations.
        pixelsize_nm : float, default=160.0
            Camera pixel size in nm, recorded in the molecule-set file when
            save_corrected_locs=True. Molecule sets store positions in pixel
            units, so this must match the acquisition for the saved coordinates
            to be meaningful outside COMET.
        pixelsize_z_nm : float or None, default=None
            Axial pixel size in nm for the saved molecule set. Defaults to
            pixelsize_nm.
        z_factor : float, default=1.0
            smappy: the overlap Gaussian's width in z as a multiple of its
            lateral width (`csrc/drift.hpp`); 1 is upstream's one sigma.
        axial_max_drift_nm : float or None, default=None
            smappy: the bound scale in z, which may differ from the lateral
            one; None is upstream's one ``max_drift_nm`` for all three.

        Returns
        -------
        drift_interp_with_frames : ndarray of shape (F, 4)
            Per-frame drift with columns [dx_nm, dy_nm, dz_nm, frame].
        corrected_locs : ndarray of shape (N, 4), optional
            Only if return_corrected_locs=True. Columns are [x_nm, y_nm, z_nm, frame],
            matching the input layout. This is the same array object as `dataset`,
            which is corrected in place.
        """

    if mode is None:
        mode = "cpu"

    loc_frames = dataset[:, -1]
    if min_max_frames is None:
        min_max_frames = (int(loc_frames.min()), int(loc_frames.max()))

    # Segment the dataset based on frame numbers into time windows

    result, sorted_dataset, idx_i, idx_j = segmentation_and_pair_indices_wrapper(
        dataset, segmentation_var, segmentation_mode, max_drift_nm, max_locs_per_segment,
        pair_indices_safety_check=pair_indices_safety_check, interactive=interactive, verbose=display)

    # Set default initial sigma if not provided
    if initial_sigma_nm is None:
        initial_sigma_nm = max_drift_nm // 3

    # Run drift optimization
    t0 = time.time()
    drift_est = optimize_3d_chunked_better_moving_avg_kd(
        result.n_segments, sorted_dataset,
        idx_i, idx_j,
        sigma_nm=initial_sigma_nm,
        target_sigma_nm=target_sigma_nm,
        drift_max_nm=max_drift_nm,
        drift_max_bound_factor=drift_max_bound_factor,
        display_steps=display,
        boxcar_width=boxcar_width,
        segmentation_result=result,
        save_intermdiate_results=save_intermediate_results,
        mode=mode, z_factor=z_factor, axial_max_drift_nm=axial_max_drift_nm
    )
    elapsed = time.time() - t0

    # Reshape and interpolate drift across all frames
    drift_est = drift_est.reshape((result.n_segments, 3))
    vld_tp = np.where(~np.isnan(drift_est[:, 0]))

    # Interpolation needs at least two knots. Hitting this usually means the
    # segmentation parameter is too coarse for the dataset (e.g. more frames per
    # window than the movie has frames), which otherwise surfaces as an opaque
    # error from deep inside SciPy.
    n_valid_segments = len(vld_tp[0])
    if n_valid_segments < 2:
        raise ValueError(
            f"Segmentation produced {n_valid_segments} usable time window(s), but drift "
            f"interpolation needs at least 2. The segmentation parameter is likely too "
            f"coarse for this dataset: segmentation_mode={segmentation_mode} with "
            f"segmentation_var={segmentation_var} over "
            f"{int(min_max_frames[1]) - int(min_max_frames[0]) + 1} frames. "
            f"Reduce segmentation_var to create more windows."
        )

    frame_interp = np.arange(0, min_max_frames[1] + 1, dtype=int)
    drift_interp = interpolate_drift(result.center_frames[vld_tp], drift_est[vld_tp], frame_interp,
                                     method=interpolation_method)
    drift_interp_with_frames = np.hstack((drift_interp, frame_interp[:, np.newaxis]))

    # Apply drift correction to original localizations
    for i in range(3):
        dataset[:, i] = dataset[:, i] - drift_interp[dataset[:, -1].astype(int), i]

    # Optionally show estimated drift curve
    if display:
        print(f"Drift estimation completed in {elapsed:.2f} seconds.")
        plt.figure()
        plt.plot(frame_interp, drift_interp)
        plt.title("Estimated Drift")
        plt.xlabel("Frames")
        plt.ylabel("Drift (nm)")
        plt.legend(['X', 'Y', 'Z'])
        plt.show()


    # Optional GT comparison plot
    if display and gt_drift is not None:
        fig, ax = plt.subplots(3, 1)
        ax[0].plot(gt_drift[:, 3], gt_drift[:, 0], label='GT Drift X')
        ax[1].plot(gt_drift[:, 3], gt_drift[:, 1], label='GT Drift Y')
        ax[2].plot(gt_drift[:, 3], gt_drift[:, 2], label='GT Drift Z')
        ax[0].plot(frame_interp, drift_interp[:, 0], label='Estimated Drift X', linestyle='--')
        ax[1].plot(frame_interp, drift_interp[:, 1], label='Estimated Drift Y', linestyle='--')
        ax[2].plot(frame_interp, drift_interp[:, 2], label='Estimated Drift Z', linestyle='--')
        ax[1].set_title("Ground Truth vs Estimated Drift")
        ax[1].set_xlabel("Frames")
        ax[0].set_ylabel("Drift (nm)")
        plt.legend()
        plt.show()

    # Optional: Save corrected localizations
    if save_corrected_locs:
        if save_filepath is None:
            save_filepath = _ask_save_filename(title="Save drift corrected localizations as molecule set",
                                              defaultextension='h5')
        # `dataset` is the full input with the drift subtracted just above, and its
        # last column is the frame number. `sorted_dataset` must not be used here:
        # it is the segmented, possibly downsampled copy taken *before* correction,
        # and its last column holds segment ids rather than frames.
        _save_dataset_as_ms_h5(dataset[:, :3], dataset[:, -1], pixelsize_nm,
                              pixelsize_z_nm=pixelsize_z_nm, filename=save_filepath)

    if save_correction_details:
        if save_filepath is None:
            save_filepath = _ask_save_filename(title="Save drift correction details in h5 file",
                                              defaultextension='h5')
        else:
            save_filepath = save_filepath.replace(".h5", "_details.h5")

        _save_drift_correction_details(save_filepath, drift_est, drift_interp, frame_interp,
                                      result, elapsed, initial_sigma_nm, target_sigma_nm, gt_drift=gt_drift)


    # Return corrected locs + drift
    if return_corrected_locs:
        return drift_interp_with_frames, dataset
    else:
        return drift_interp_with_frames


def _lbfgsb_options(sigma_eff_nm, target_sigma_nm):
    """Optimizer options for a sigma step, coarse ones first (see above)."""
    if LBFGSB_OPTIONS_COARSE is not None and sigma_eff_nm > target_sigma_nm:
        return LBFGSB_OPTIONS_COARSE
    return LBFGSB_OPTIONS


def optimize_3d_chunked_better_moving_avg_kd(n_segments, locs_nm, idx_i, idx_j, sigma_nm=30, drift_max_nm=300,
                                             target_sigma_nm=30, display_steps=False,
                                             save_intermdiate_results=False,
                                             boxcar_width=3, drift_max_bound_factor=2,
                                             segmentation_result=None,
                                             mode=None, return_calc_time=False,
                                             z_factor=1.0, axial_max_drift_nm=None):
    """
    Estimate per-segment drift (mu) by minimizing the negative Gaussian-overlap cost
    with an L-BFGS-B optimizer and a coarse-to-fine schedule on sigma.

    The routine operates on temporally segmented localizations and reuses a static
    neighbor graph (pairs within drift_max_nm). Between optimizer steps, a moving
    average (boxcar) can be applied to mu as temporal regularization. Sigma is
    reduced iteratively from `sigma_nm` toward `target_sigma_nm` for robust
    convergence.

    Parameters
    ----------
    n_segments : int
        Number of temporal segments S (0..S-1). One 3D drift vector is estimated per segment.
    locs_nm : ndarray of shape (M, 3)
        Kept localizations in nanometers, columns [x, y, z]; typically already masked/downsampled.
    sigma_nm : float, default=30
        Initial Gaussian width (coarse scale) for the overlap kernel.
    drift_max_nm : float, default=300
        Maximum expected drift (nm). Also used as the radius for neighbor pairs and
        as the L-BFGS-B bound scale (see `drift_max_bound_factor`).
    target_sigma_nm : float, default=30
        Target / final Gaussian width (fine scale). The optimizer reduces sigma toward
        this value over iterations.
    display_steps : bool, default=False
        If True, print or log intermediate progress per iteration/scale.
    save_intermdiate_results : bool, default=False
        If True, save intermediate states (e.g., mu after iterations/scales) for inspection.
        (Name kept as in code.)
    boxcar_width : int, default=3
        Temporal smoothing width (in segments) for a moving average applied to mu between steps.
        Use 0 or 1 to disable smoothing.
    drift_max_bound_factor : float, default=2
        Multiplier for L-BFGS-B bounds around +- drift_max_nm to keep updates physically reasonable.
    segmentation_result : object or None, default=None
        Segmentation info and metadata. Expected to provide, at minimum:
        - segment IDs per localization
        - center frames per segment
        - any additional structures required by backend (e.g., pair indices)
        If None, pairs/ids may be built internally depending on implementation.
    mode : str, default="cpu"
        "cpu", or "cpu_qc" for quality control (the only backends vendored).
    return_calc_time : bool, default=False
        If True, also return the total computation time in seconds.

    Returns
    -------
    mu : ndarray of shape (S, 3)
        Estimated per-segment drift (dx, dy, dz) in nanometers.
    calc_time_s : float, optional
        Only when `return_calc_time=True`. Wall-clock time for the optimization.
        """

    if segmentation_result is None:
        segmentation_result = {}
    if mode is None:
        mode = "cpu"
    intermediate_results_filehandle = None
    sigma_factor = 1.0

    # smappy: the CPU arrays, built once and reused by every evaluation;
    # upstream's CUDA and torch device copies went with those backends
    coords = locs_nm[:, :3].astype(np.float32).copy()
    times = locs_nm[:, 3].astype(np.int32).copy()

    chunk_size = int(1E8)  # 1E7

    quality_control = mode.endswith("_qc")
    if mode not in ("cpu", "cpu_qc"):
        raise ValueError(f"backend {mode!r}: only the CPU one is vendored")
    d_coords = coords
    d_times = times
    d_sigma = sigma_nm
    d_idx_i, d_idx_j = idx_i, idx_j
    # The compiled CPU kernel allocates its own accumulator and needs no
    # per-pair scratch; a (n_pairs,) float64 buffer would be 800 MB at 100 M
    # pairs, for nothing.
    d_val = None
    d_deri = None
    wrapper = CPU_WRAPPER
    if quality_control:
        qc_wrapper = cpu_wrapper_chunked_qc
    if z_factor != 1.0:
        # smappy: the width per axis, which only smappy's wrappers take
        from functools import partial
        wrapper = partial(wrapper, z_factor=z_factor)
        if quality_control:
            qc_wrapper = partial(qc_wrapper, z_factor=z_factor)

    # Initial drift estimate + bounds
    drift_est = np.zeros(n_segments * 3)
    # smappy: z's bound may be its own (`axial_max_drift_nm`); upstream's is one for all
    axial = drift_max_nm if axial_max_drift_nm is None else axial_max_drift_nm
    per_axis = [drift_max_nm * drift_max_bound_factor] * 2 + [axial * drift_max_bound_factor]
    bounds = [(-b, b) for b in per_axis] * n_segments

    drift_est_gradient = np.inf
    fails = 0
    done = False
    itr_counter = 0
    start_time = time.time()

    while not done:
        # Apply boxcar smoothing to current estimate
        tmp = drift_est.reshape((-1, 3))
        for i in range(3):
            tmp[:, i] = convolve(tmp[:, i], np.ones(boxcar_width) / boxcar_width)
        drift_est = tmp.flatten()

        # Run L-BFGS-B optimization step
        result = minimize(wrapper, drift_est, method='L-BFGS-B',
                          args=(
                              d_coords, d_times, d_idx_i, d_idx_j, d_sigma, sigma_factor, d_val, d_deri, chunk_size),
                          jac=True, bounds=bounds,
                          # 'disp' was dropped from the L-BFGS-B options in newer SciPy and now
                          # raises OptimizeWarning; progress is reported through _log instead.
                          options=dict(_lbfgsb_options(sigma_nm * sigma_factor,
                                                              target_sigma_nm)))
        itr_counter += 1
        _log(display_steps, f"Iteration {itr_counter}: status = {result.status}, success = {result.success}")
        _log(display_steps, f"  current sigma: {np.round(sigma_nm * sigma_factor, 2)} nm")

        # Optionally save intermediate result to HDF5
        if save_intermdiate_results:
            intermediate_results_filehandle = save_intermediate_results_wrapper(drift_est_nm=drift_est.reshape(-1, 3),
                                                                                locs_nm=locs_nm,
                                                                                sigma_nm=sigma_nm,
                                                                                sigma_factor=sigma_factor,
                                                                                itr_counter=itr_counter, fails=fails,
                                                                                segmentation_result=segmentation_result,
                                                                                filehandle=intermediate_results_filehandle)
        # Update if successful
        if result.success:
            delta = np.median((result.x - drift_est) ** 2)
            _log(display_steps, f"  drift estimate gradient: {delta}")
            _log(display_steps, f"  previous gradient: {drift_est_gradient}")
            # Check convergence
            if (delta > drift_est_gradient or sigma_nm * sigma_factor <= 1.0) and sigma_nm * sigma_factor <= target_sigma_nm:
                done = True
                calc_time = time.time() - start_time
                _log(display_steps, f"Optimization completed in {calc_time:.2f} s")
            else:
                sigma_factor /= 1.5
                drift_est_gradient = delta
                drift_est = result.x
        else:
            fails += 1
            if fails > 2:
                sigma_factor *= 2
                _log(display_steps, "Restarting with larger sigma_factor")
            if fails > 5:
                raise RuntimeError("L-BFGS-B Optimization failed after multiple retries")

    if quality_control:
        # Experimental feature: Still under review!
        # Compute and plot quality metrics after each successful optimization step
        loss, grad, qc = qc_wrapper(
            drift_est,
            d_coords, d_times,
            d_idx_i, d_idx_j,
            d_sigma, sigma_factor,
            d_val, d_deri,
            chunk_size
        )
        idx_flawed = FLAG_SEGMENTS(qc["Q_obs"], qc["Q_null"])
        global LAST_QUALITY_CONTROL
        LAST_QUALITY_CONTROL = {"flagged": idx_flawed, "n_segments": len(qc["Q_obs"]),
                                "Q_obs": qc["Q_obs"], "Q_null": qc["Q_null"],
                                "pairs": qc["window_pairs"]}
        _log(display_steps, f"Quality control: {len(idx_flawed)} of {len(qc['Q_obs'])} "
                            f"time windows flagged and interpolated over.")
        if display_steps:
            plot_q_with_baseline(qc["Q_obs"], qc["Q_null"],
                                 pairs=qc["window_pairs"],
                                 window=qc["window"],
                                 title=f"Normalized overlap per pair ({mode})")
            if len(idx_flawed) > 0:
                plt.figure()
                plt.plot(drift_est.reshape((-1, 3)))
                plt.vlines(idx_flawed, np.min(drift_est), np.max(drift_est), color='r',
                           label='pot. flawed indices', alpha=0.4)
                plt.legend()
            plt.show()
        drift_est = drift_est.reshape((-1, 3))
        drift_est[idx_flawed] = np.nan
        drift_est = drift_est.flatten()
        ###################
    if return_calc_time:
        return drift_est, time.time() - start_time, itr_counter
    else:
        return drift_est


def segmentation_and_pair_indices_wrapper(dataset, segmentation_var, segmentation_mode, max_drift_nm,
                                          max_locs_per_segment, pair_indices_safety_check=False, hard_limit_pairs=None,
                                          interactive=False, verbose=False):
    if not segmentation_mode == -1: # -1 is for pre-segmented data
        result = segmentation_wrapper(dataset[:, -1], segmentation_var, segmentation_mode,
                                      max_locs_per_segment, return_param_dict=True)
    else:
        # pre segmented data, anyway we set these values in case auto downsampling is needed
        segmentation_mode = 2  # dummy --> segment per frame ...
        segmentation_var = 1    # dummy --> ... using 1 frame per segment
    if pair_indices_safety_check:
        n_pairs_est = estimate_pairs(dataset[result.loc_valid, :3], max_drift_nm)
        _log(verbose, f"Estimated number of pairs within {max_drift_nm} nm: {n_pairs_est:,}")
        if hard_limit_pairs is not None and n_pairs_est > hard_limit_pairs:
            raise RuntimeError(f"Estimated number of pairs {n_pairs_est} exceeds hard limit of {hard_limit_pairs}. "
                               f"Aborting to avoid crash.")
        if n_pairs_est > 5e8:
            warnings.warn(
                f"Estimated number of pairs is very large ({n_pairs_est:,}). "
                f"Automatic down-sampling is usually required above 500 million; "
                f"billions of pairs can exhaust memory. Consider setting "
                f"max_locs_per_segment, or hard_limit_pairs to abort instead.",
                RuntimeWarning, stacklevel=2)
            if interactive:
                ans = input("Continue anyway? (y/n): ")
                if ans.lower() != 'y':
                    raise RuntimeError("Aborted by user due to large estimated number of pairs.")
    idx_i, idx_j, successful = pair_indices_kdtree(dataset[result.loc_valid, :3], max_drift_nm)
    if not successful:
        if max_locs_per_segment is None:
            max_locs_per_segment = int(result.out_dict['locs_per_segment'].max())
    while not successful:
        max_locs_per_segment = int(max_locs_per_segment * 0.9)
        _log(verbose, "Segmentation and Pairing attempt failed, automatic down-sampling active...")
        _log(verbose, f"Retrying segmentation with max_locs_per_segment={max_locs_per_segment}...")
        result = segmentation_wrapper(dataset[:, -1], segmentation_var, segmentation_mode,
                                      max_locs_per_segment, return_param_dict=True)
        sorted_dataset = dataset.copy()
        sorted_dataset[:, -1] = result.loc_segments
        sorted_dataset = sorted_dataset[result.loc_valid]
        idx_i, idx_j, successful = pair_indices_kdtree(sorted_dataset[:, :3], max_drift_nm)
    _log(verbose, f"Segmentation and Pairing successful resulting in {result.n_segments:,} time windows with on "
                  f"average {int(np.median(result.out_dict['locs_per_segment']))} locs per time window. "
                  f"{len(idx_i):,} pairs were found.")
    sorted_dataset = dataset.copy()
    sorted_dataset[:, -1] = result.loc_segments
    sorted_dataset = sorted_dataset[result.loc_valid]
    return result, sorted_dataset, idx_i, idx_j


def save_intermediate_results_wrapper(drift_est_nm, locs_nm, sigma_nm, sigma_factor, itr_counter, fails,
                                      segmentation_result, filehandle=None):
    if filehandle is None:
        filename = _ask_save_filename(title="Save intermediate results h5 file",
                                     defaultextension=".h5")
        filehandle = h5py.File(filename, 'a')
    # Save drift + state info under a named HDF5 group
    filehandle.create_group(f"iteration_{itr_counter}")
    filehandle[f"iteration_{itr_counter}"]['drift_estimate_nm'] = drift_est_nm
    filehandle[f"iteration_{itr_counter}"]['locs_nm'] = locs_nm
    filehandle[f"iteration_{itr_counter}"]['sigma_nm'] = sigma_nm
    filehandle[f"iteration_{itr_counter}"]['sigma_factor'] = sigma_factor
    filehandle[f"iteration_{itr_counter}"]['fails'] = fails
    filehandle[f"iteration_{itr_counter}"]['timestamp'] = time.time()
    if "segmentation_result" not in filehandle.keys():
        filehandle.create_group("segmentation_result")
        filehandle["segmentation_result"]["n_segments"] = segmentation_result.n_segments
        filehandle["segmentation_result"]["center_frames"] = segmentation_result.center_frames
        filehandle["segmentation_result"]["loc_segments"] = segmentation_result.loc_segments
        filehandle["segmentation_result"]["loc_valid"] = segmentation_result.loc_valid
    return filehandle
