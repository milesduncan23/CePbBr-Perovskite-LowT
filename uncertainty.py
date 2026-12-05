import io
import os
import time
import contextlib
import multiprocessing

import numpy as np

# Intel's maths library behind numpy in the conda env, used to give each Monte Carlo worker one thread (see one_thread).
# Not there with other numpy builds: the workers then keep the default
try:
    import mkl
except ImportError:
    mkl = None

import config as cfg
import fitting # Always used as fitting.<name>: fitting.active_sample has to be read when it is needed (see use_sample),
               # a "from fitting import active_sample" would only copy it once, when this file is first imported

# Uncertainties of the fits in fitting.py, kept apart from the fits themselves: fitting.py only fits, and everything here
# works out how far those fits could be off. Two methods (UNCERTAINTY in config):
#   "linearized"  - from how sharply the fit's cost rises around its solution: joint_covariance for the joint fit,
#                   spectrum_covariance for every spectrum on its own (JOINT_FIT off)
#   "monte-carlo" - refits synthetic copies of the sample through the same fit chain (monte_carlo_covariance)
# main.py asks for them through peak_covariances, and turns them into uncertainty bars with peak_uncertainties

# ==========================================
# Limits
# ==========================================

def eta_on_limit(j, eta):
    # True if peak j is a pseudo_voigt whose eta sits on either end of ETA_BOUNDS (config), within 0.1% of its range:
    # 0 or 1, a pure Gaussian or a pure Lorentzian, the ends of the line shape itself. The linearized uncertainties hold
    # such an eta fixed, as the fits do: ETA_BOUNDS are hard limits everywhere. Left free, the jacobian alone would let it
    # move both ways and hand that freedom on to the peak's area, while the real fit and every Monte Carlo copy stay put.
    # Never true for a gauss_exp: its tail limits are our choice (TAIL_BOUNDS in config)
    if fitting.is_asymmetric(j):
        return False
    eta_lo = cfg.ETA_BOUNDS[0]
    eta_hi = cfg.ETA_BOUNDS[1]
    tol = 1e-3 * (eta_hi - eta_lo)
    return eta - eta_lo < tol or eta_hi - eta < tol

# ==========================================
# Method
# ==========================================

def uncertainty_method(name):
    # The uncertainty method to use: name is UNCERTAINTY from config (None if it is missing there). Returns "linearized"
    # or "monte-carlo" (see config); anything else prints a warning and falls back to "linearized"
    if name is None:
        print('Warning: no uncertainty method specified (UNCERTAINTY in config), defaulting to "linearized"')
        return "linearized"
    if name not in ("linearized", "monte-carlo"):
        print(f'Warning: unknown uncertainty method {name!r} (UNCERTAINTY in config), defaulting to "linearized"')
        return "linearized"
    return name

def peak_covariances(x, spectra, powers, fits, offsets, slopes, joint, methods):
    # Covariance of every peak's (amp, center, sigma, eta or tail) between every two powers [power, power, peak, 4, 4],
    # by each method in methods ("linearized" and / or "monte-carlo", see config), as {method: covariance}
    # x: energy axis; spectra: one y array per power, low -> high; powers: mW; fits, offsets, slopes: the final fit
    # joint: what fitting.fit_joint hands back for the linearized method, None without the joint fit (JOINT_FIT off): then
    # the linearized covariance comes from every spectrum on its own, and the Monte Carlo copies skip the joint fit too
    peak_covs = {}

    if "linearized" in methods:
        if joint is None:
            noise = []
            for k in range(0, len(spectra)):
                noise.append(fitting.noise_level(spectra[k]))
            peak_covs["linearized"] = spectrum_covariance(x, fits, noise)
        else:
            peak_covs["linearized"] = joint_covariance(joint)

    if "monte-carlo" in methods:
        peak_covs["monte-carlo"] = monte_carlo_covariance(x, spectra, powers, fits, offsets, slopes, joint)

    return peak_covs

# ==========================================
# Linearized
# ==========================================

def joint_covariance(joint):
    # Linearized covariance of the joint fit (fitting.fit_joint), [power, power, peak, 4, 4]: C = (J^T J)^-1, with J the
    # jacobian of every residual at the solution. The misfit rows are in noise units already (W = 1 / noise^2); the
    # knot, shift and gap rows count as extra measurements, so the shared widths and the ties narrow the uncertainties
    # just as they narrow the fit (a pair held at min_gap has its separation fixed). Parameters on a limit are treated as
    # free, except an eta on 0 or 1 (see eta_on_limit)
    # joint: fit_joint's hand-back, {"jac", "misfit", "curvature_rows", "weights", "q", "eta_index", "a_map"} (see there)

    # ==========================================
    # Settings
    # ==========================================

    # Count a spectrum's leftover misfit as extra noise where it is above the noise, so its uncertainties grow to match.
    # Only with NOISE_WEIGHTS = "spectrum" (config): its noise is the dark noise at every point, too small under the
    # bright peaks (shot noise), and this makes up for it. "point" weights measure that noise already
    misfit_scale = False
    if joint["weights"] == "spectrum":
        misfit_scale = True

    jac = joint["jac"]
    misfit = joint["misfit"] # [power, point], noise units
    q = joint["q"]
    eta_index = joint["eta_index"]
    a_map = joint["a_map"]
    n_pow, n_pts = misfit.shape
    n = a_map.shape[0]
    n_par = jac.shape[1]

    # Leftover misfit of each spectrum in noise units (1 = fits to the noise). Where it is above 1, that spectrum's rows
    # are scaled down by it, the same as raising its noise to the real scatter around the fit
    if misfit_scale:
        row_scale = np.ones(jac.shape[0])
        for k in range(0, n_pow):
            spread = max(1.0, np.sqrt(np.mean(misfit[k]**2)))
            row_scale[k * n_pts:(k + 1) * n_pts] = 1.0 / spread
            if joint["curvature_rows"]:
                row_scale[(n_pow + k) * n_pts:(n_pow + k + 1) * n_pts] = 1.0 / spread # Its curvature rows too
        jac = jac * row_scale[:, None]

    # eta knots on 0 or 1 are held fixed (see eta_on_limit): their columns are left out of the inversion, so they get no
    # uncertainty
    free = np.ones(n_par, dtype=bool)
    for j in range(0, n):
        for m in range(0, eta_index.shape[1]):
            p = eta_index[j, m]
            if eta_on_limit(j, q[p]):
                free[p] = False
    jac = np.ascontiguousarray(jac[:, free]) # Kept row by row in memory like the full jacobian, so the sums below come
                                             # out the same to the last digit as without any held parameter

    # Each column is scaled to length 1 before inverting and scaled back after, so amplitudes (~1e5) and centers
    # (~1e-3 eV) don't ruin the inversion
    scale = np.linalg.norm(jac, axis=0)
    jac_s = jac / scale
    cov_free = np.linalg.inv(jac_s.T @ jac_s) / np.outer(scale, scale)
    cov = np.zeros((n_par, n_par)) # Held parameters keep rows and columns of 0
    cov[np.ix_(free, free)] = cov_free

    # Covariance of every peak's (amp, center, sigma, eta) between every two powers k and k2: each is a fixed sum of fit
    # parameters (center = pattern center + shift, sigma and eta = knot-weighted knots), written as a_map[j, k] @ q, so
    # their covariance is a_map[j, k] @ C @ a_map[j, k2]^T. The blocks between two different powers are not 0: the shared
    # pattern centers, width knots and shift tie make a peak's errors at neighbouring powers move together, which
    # mostly cancels in the slope of log J vs log P (see fitting.local_exponent)
    peak_cov = np.zeros((n_pow, n_pow, n, 4, 4))
    for j in range(0, n):
        for k in range(0, n_pow):
            a_cov = a_map[j, k] @ cov
            for k2 in range(0, n_pow):
                peak_cov[k, k2, j] = a_cov @ a_map[j, k2].T

    return peak_cov

def spectrum_covariance(x, fits, noise):
    # Covariance of every peak's (amp, center, sigma, eta) between every two powers, [power, power, peak, 4, 4], for fits
    # that treat every spectrum on its own (fitting.fit_free and fitting.fit_locked, i.e. JOINT_FIT off; with the joint
    # fit, see joint_covariance). Two spectra fit on their own share no parameters, so every block between two different
    # powers is 0. Within one spectrum:
    # C = (D^T W D)^-1 per spectrum, with D how the fitted spectrum changes with every parameter at every point (exact
    # derivatives, see fitting.pseudo_voigt_derivs) and W = 1 / noise^2 at every point. Faint or overlapping peaks get
    # large uncertainties here, since every spectrum picks its own widths
    # Peaks below the detection limit (DETECTION_SNR in config) measure nothing but their height: their center, sigma
    # and eta are left out of C (it could not be inverted otherwise) and their block stays NaN.
    # An eta on 0 or 1 is held fixed (see eta_on_limit): left out of C, uncertainty 0
    # x: energy axis; fits: [power, peak, parameter] (amp, center, sigma, eta); noise: one per power
    n_pow, n = fits.shape[0], fits.shape[1]
    x_mid = 0.5 * (x.min() + x.max()) # Middle of the energy axis, where fitting.background() measures the slope from

    peak_cov = np.zeros((n_pow, n_pow, n, 4, 4))
    for k in range(0, n_pow):
        # D: one column per free parameter; col[j, p] is where peak j's parameter p sits (-1 = left out)
        cols = []
        col = np.full((n, 4), -1)
        for j in range(0, n):
            amp = fits[k, j, 0]
            derivs = fitting.peak_profile_derivs(x, fits[k, j], j) # d_amp, d_center, d_sigma, d_eta (or d_tail)
            detected = amp >= cfg.DETECTION_SNR * noise[k]
            for p in range(0, 4):
                if p == 3 and eta_on_limit(j, fits[k, j, 3]):
                    continue # Held fixed: no column, so no uncertainty
                if p == 0 or detected:
                    col[j, p] = len(cols)
                    cols.append(derivs[p])
        cols.append(np.ones_like(x)) # Background offset
        cols.append(x - x_mid)       # Background slope
        D = np.array(cols).T         # [point, parameter]

        # C = (D^T W D)^-1 with W = 1 / noise^2. Each column is scaled to length 1 before inverting and scaled back
        # after, so amplitudes (~1e5) and centers (~1e-3 eV) don't ruin the inversion
        scale = np.linalg.norm(D, axis=0)
        D_s = D / scale
        C = np.linalg.inv(D_s.T @ D_s) * noise[k]**2 / np.outer(scale, scale)

        for j in range(0, n):
            if col[j, 1] < 0:
                peak_cov[k, k, j] = np.nan # Below the detection limit
                continue
            # Parameters held fixed (no column) keep rows and columns of 0
            for a in range(0, 4):
                for b in range(0, 4):
                    if col[j, a] >= 0 and col[j, b] >= 0:
                        peak_cov[k, k, j, a, b] = C[col[j, a], col[j, b]]

    return peak_cov

# ==========================================
# Monte Carlo
# ==========================================

def monte_carlo_covariance(x, spectra, powers, fits, offsets, slopes, joint):
    # Covariance of every peak's (amp, center, sigma, eta or tail) between every two powers [power, power, peak, 4, 4],
    # from a full-chain Monte Carlo (parametric bootstrap): n_copies synthetic copies of the sample, each the fit plus
    # fresh noise of the size measured at every point (see fitting.point_noise), each refitted exactly as the real data
    # is (fitting.fit_each_power, then fitting.fit_joint if the real fit used it). How far the copies' fits spread is how
    # far the whole procedure's result moves with the noise: the template slide, the high-to-low power path, the bounds
    # and which of several equally good fits it lands on all count, which the linearized covariance (small changes
    # around one solution) cannot see.
    # Not covered: anything the model itself gets wrong (line shape, background), since the copies are made from it.
    # Peaks on a limit in most copies get too small a spread (the limit cuts it off); undetected peaks are cut later (main.py)
    # spectra: the measured spectra, low -> high power; fits, offsets, slopes: the final fit to them
    # joint: fitting.fit_joint's hand-back (None without the joint fit), only to tell whether the copies need it too

    # ==========================================
    # Settings
    # ==========================================

    n_copies = cfg.MC_COPIES  # Synthetic copies, see config
    seed = cfg.MC_SEED        # Same seed = same noise = same uncertainties every run
    n_workers = getattr(cfg, "MC_WORKERS", None) # Copies refitted at the same time, see config. Missing from config = None
    if n_workers is None:                        # None = every core but two
        n_workers = max(1, os.cpu_count() - 2)

    # Every sample gets its own noise: the copies are drawn from the seed AND the sample. From the seed alone, copy c of
    # every sample would get the same random numbers (all samples have the same number of points), tying their
    # uncertainties together
    sample = fitting.active_sample
    if sample is None:
        raise ValueError("monte_carlo_covariance: no sample is set (call fitting.use_sample first), each sample needs its own noise")

    # The copies go through the same fits as the real data: the joint fit (with the same curvature weight) only if it was used
    joint_fit = joint is not None
    curv_weight = 0
    if joint_fit:
        curv_weight = joint["curv_weight"]

    t_start = time.time()
    n_pow = len(spectra)
    n = fits.shape[1]

    # The fit to every power (noise-free) and the noise at every point of it, measured from the real residual
    clean = np.zeros((n_pow, len(x)))
    noise = np.zeros((n_pow, len(x)))
    for k in range(0, n_pow):
        signal = np.zeros_like(x)
        for j in range(0, n):
            signal += fitting.peak_profile(x, fits[k, j], j)
        clean[k] = fitting.background(x, offsets[k], slopes[k]) + signal
        noise[k] = fitting.point_noise(spectra[k], clean[k], signal)

    jobs = []
    for c in range(0, n_copies):
        jobs.append((x, clean, noise, powers, joint_fit, curv_weight, seed, sample, c))

    # Refit the copies, n_workers at a time. "fork" starts each worker as a copy of this process, so main.py is not run
    # again in every worker (the other start methods would); where fork does not exist (Windows), one copy at a time
    if n_workers > 1 and "fork" in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context("fork").Pool(n_workers, initializer=one_thread) as pool:
            copy_fits = pool.map(monte_carlo_copy, jobs)
    else:
        copy_fits = []
        for job in jobs:
            copy_fits.append(monte_carlo_copy(job))

    # Copies whose fit failed are left out
    good = []
    for f in copy_fits:
        if f is not None:
            good.append(f)
    good = np.array(good) # [copy, power, peak, parameter]
    if len(good) < 2:
        raise RuntimeError(f"monte_carlo_covariance(): only {len(good)} of {n_copies} copies could be refitted")

    # Spread of the copies' fits: covariance of each peak's 4 parameters between every two powers
    dev = good - good.mean(axis=0)
    peak_cov = np.zeros((n_pow, n_pow, n, 4, 4))
    for j in range(0, n):
        for k in range(0, n_pow):
            for k2 in range(0, n_pow):
                peak_cov[k, k2, j] = dev[:, k, j, :].T @ dev[:, k2, j, :] / (len(good) - 1)

    print(f"    Monte Carlo: {len(good)} of {n_copies} copies refitted in {time.time() - t_start:.0f} s")
    return peak_cov

def one_thread():
    # Runs once in every Monte Carlo worker as it starts: one maths thread each, since the workers already fill the
    # cores and more threads each would only slow them down. Only the workers: main.py's own fits keep their threads
    if mkl is not None:
        mkl.set_num_threads(1)

def monte_carlo_copy(job):
    # One synthetic copy for monte_carlo_covariance: the noise-free fit plus fresh noise, refitted from scratch
    # (fitting.fit_each_power, then fitting.fit_joint if joint_fit). Returns its fits [power, peak, parameter], None if it failed
    x, clean, noise, powers, joint_fit, curv_weight, seed, sample, c = job

    rng = np.random.default_rng([seed, sample, c]) # Its own noise, the same every run, different in every sample
    y = clean + noise * rng.standard_normal(clean.shape)
    spectra = []
    for k in range(0, len(y)):
        spectra.append(y[k])

    try:
        with contextlib.redirect_stdout(io.StringIO()): # The copies' limit messages would bury the real fit's
            fits, offsets, slopes = fitting.fit_each_power(x, spectra)
            if joint_fit:
                fits, offsets, slopes, _ = fitting.fit_joint(x, spectra, powers, fits, offsets, slopes, curv_weight)
    except Exception:
        return None
    return fits

# ==========================================
# Peak Uncertainties
# ==========================================

def peak_uncertainties(fits, peak_cov):
    # Uncertainty of every peak's area J and centre, [power, peak] each, from the covariance of its (amp, center, sigma,
    # eta) by one method (see peak_covariances). The area's uncertainty carries amp, sigma and eta through
    # fitting.line_area, correlations included, so two peaks that trade area between them get large uncertainties.
    # Also the covariance of each peak's areas between powers [peak, power, power], for the exponent's uncertainty
    # (see fitting.local_exponent): its diagonal is area_errs^2
    # fits: [power, peak, parameter] (amp, center, sigma, eta or tail); peak_cov: [power, power, peak, 4, 4], NaN = no uncertainty
    n_pow, n = fits.shape[0], fits.shape[1]

    # How J changes with (amp, center, sigma, eta or tail), at every power and peak (see fitting.line_area)
    grad = np.zeros((n_pow, n, 4))
    for k in range(0, n_pow):
        for j in range(0, n):
            grad[k, j] = fitting.line_area(fits[k, j], j)[1]

    area_cov = np.zeros((n, n_pow, n_pow))
    for j in range(0, n):
        for k in range(0, n_pow):
            for k2 in range(0, n_pow):
                area_cov[j, k, k2] = grad[k, j] @ peak_cov[k, k2, j] @ grad[k2, j]

    area_errs = np.full((n_pow, n), np.nan)
    centre_errs = np.full((n_pow, n), np.nan)
    for k in range(0, n_pow):
        for j in range(0, n):
            area_errs[k, j] = np.sqrt(area_cov[j, k, k])
            centre_errs[k, j] = np.sqrt(peak_cov[k, k, j, 1, 1])

    return area_errs, centre_errs, area_cov
