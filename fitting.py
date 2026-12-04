import io
import os
import time
import contextlib
import multiprocessing

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.signal import savgol_filter, savgol_coeffs
from scipy.special import erf
from numpy.polynomial import Chebyshev

# Intel's maths library behind numpy in the conda env, used to give each Monte Carlo worker one thread (see one_thread).
# Not there with other numpy builds: the workers then keep the default
try:
    import mkl
except ImportError:
    mkl = None

import config as cfg

# ==========================================
# Data Loading
# ==========================================

def load_sample(file_path):
    # Reads one sample's spreadsheet, returns the energy axis and one spectrum per power column

    df = pd.read_excel(file_path, sheet_name='Sheet1')

    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df = df.sort_values(by='Energy').reset_index(drop=True)

    power_cols = [c for c in df.columns if c != 'Energy']

    x_data = df['Energy'].values
    spectra = {}
    for power in power_cols:
        spectra[power] = df[power].values # Keeps the spreadsheet's column order (low -> high power)

    return x_data, spectra

def noise_level(y):
    # Noise level: robust (MAD) spread of point-to-point differences, which peaks barely affect;
    # the sqrt(2) is because a difference of two noisy points has twice the variance
    d = np.diff(y)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)

def point_noise(y, y_fit, signal):
    # Noise level at every point of one spectrum. The noise grows with the signal (shot noise: under the bright peaks
    # it is 2-10x the dark noise), so one noise_level per spectrum is too small under the peaks and too big beside them.
    # Measured from the fit's residual: its second differences remove the residual's smooth part (misfit) and leave
    # the point-to-point noise, which is measured in bins of the fitted signal and read off at every point
    # y: measured spectrum; y_fit: total fit (background + peaks); signal: the fitted peaks alone, without the background

    # ==========================================
    # Settings
    # ==========================================

    n_bins = 10     # Signal bins, each holding the same number of points
    min_points = 30 # Bins with fewer points are skipped

    resid = y - y_fit
    d2 = resid[:-2] - 2 * resid[1:-1] + resid[2:] # White noise of sigma gives var(d2) = 6 sigma^2 (checked: the noise is white)
    s = np.maximum(signal[1:-1], 0.0)

    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    bin_signal = []
    bin_noise = []
    for b in range(0, n_bins):
        inside = (s >= edges[b]) & (s <= edges[b + 1])
        if np.sum(inside) < min_points:
            continue
        d = d2[inside]
        bin_signal.append(np.median(s[inside]))
        bin_noise.append(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6))

    # Straight line between bins, the first / last bin's noise beyond them
    return np.interp(np.maximum(signal, 0.0), bin_signal, bin_noise)

def curvature(y):
    # Smoothed second derivative (Savitzky-Golay, 21 points ~ 2.6 meV wide): large wherever the spectrum bends,
    # so a dip or a sharp top stands out. Divided by the filter's noise gain, so its noise matches the spectrum's
    window = 21
    order = 3
    gain = np.linalg.norm(savgol_coeffs(window, order, deriv=2))
    return savgol_filter(y, window, order, deriv=2, axis=-1) / gain

# ==========================================
# Peak Fitting
# ==========================================

def pseudo_voigt(x, amp, center, sigma, eta):
    g = np.exp(-(x - center)**2 / (2 * sigma**2)) # Gaussian
    gamma = sigma * np.sqrt(2 * np.log(2)) # Gaussian HWHM
    l = gamma**2 / ((x - center)**2 + gamma**2) # Lorentzian with Gaussian FWHM

    # Scale output between Gaussian and Lorentzian using factor eta
    return amp * (eta * l + (1 - eta) * g)

def gauss_exp(x, amp, center, sigma, tail):
    # Asymmetric line: a Gaussian (height amp at center, width sigma) whose high-energy side turns into an exponential
    # tail exp(-(x - center) / tail), from the point where the two fall equally steeply (center + sigma^2 / tail), so the
    # line stays smooth. The steep low-energy edge and long high-energy tail seen on E1-E4 and above H1.
    # Same 4 parameters as pseudo_voigt with tail (eV) in place of eta: amp is still the height and center the maximum.
    # A short tail starts far out, so tail -> 0 is the plain Gaussian
    u = x - center
    u_tail = sigma**2 / tail # Where the tail takes over
    core = np.exp(-u**2 / (2 * sigma**2))
    # The exponential is only used past u_tail, where it is below 1; capping it at 1 keeps it from overflowing elsewhere
    expo = np.exp(np.minimum(sigma**2 / (2 * tail**2) - u / tail, 0.0))
    return amp * np.where(u <= u_tail, core, expo)

# Sample being fitted or plotted right now (index into FILES, config), set by use_sample(). Read by is_asymmetric(), for
# the entries in ASYMMETRIC_PEAKS (config) that hold for one sample, like "H1_40%", and by monte_carlo_covariance(), which
# gives every sample its own noise
active_sample = None

def use_sample(i):
    # Tells the fit which sample it is working on (index into FILES, config): for the entries in ASYMMETRIC_PEAKS that
    # hold for one sample, like "H1_40%", and for the Monte Carlo noise (see monte_carlo_covariance). main.py calls it
    # before fitting and before plotting each sample. The Monte Carlo workers are copies of the process, so they keep it
    global active_sample
    active_sample = i

def asymmetric_entry(entry):
    # Splits one ASYMMETRIC_PEAKS entry (config) into its peak name and the samples it holds for (indices into FILES):
    # "H1" -> ("H1", None), None = every sample; "H1_40%" -> ("H1", [4]). The part after the last "_" is matched to the
    # first word of each sample's DOPE_LABELS or LI_LABELS entry, so "H1_40%", "H1_0%" and "H1_Undoped" all work
    if entry in cfg.PEAK_NAMES:
        return entry, None
    if "_" not in entry:
        raise ValueError(f"ASYMMETRIC_PEAKS (config): no peak called {entry!r} in PEAK_NAMES")

    name, _, tag = entry.rpartition("_")
    if name not in cfg.PEAK_NAMES:
        raise ValueError(f"ASYMMETRIC_PEAKS (config): no peak called {name!r} (in {entry!r}) in PEAK_NAMES")
    samples = []
    for i in range(0, len(cfg.FILES)):
        if tag == cfg.DOPE_LABELS[i].split()[0] or tag == cfg.LI_LABELS[i].split()[0]:
            samples.append(i)
    if len(samples) == 0:
        raise ValueError(f"ASYMMETRIC_PEAKS (config): no sample called {tag!r} (in {entry!r}); after the \"_\" goes the "
                         f"first word of a sample's DOPE_LABELS or LI_LABELS entry, e.g. \"H1_40%\"")
    return name, samples

def is_asymmetric(j):
    # True if peak j (template order) is fitted with gauss_exp: its name in PEAK_NAMES is in ASYMMETRIC_PEAKS (config),
    # either on its own (every sample) or with the sample being worked on (like "H1_40%", see use_sample)
    asymmetric = False
    for entry in cfg.ASYMMETRIC_PEAKS:
        name, samples = asymmetric_entry(entry) # Checks every entry, so a misspelt one always stops the run
        if j >= len(cfg.PEAK_NAMES) or name != cfg.PEAK_NAMES[j]:
            continue
        if samples is None:
            asymmetric = True
        elif active_sample is None:
            raise ValueError(f"ASYMMETRIC_PEAKS (config): {entry!r} holds for one sample, but no sample is set "
                             f"(call fitting.use_sample first)")
        elif active_sample in samples:
            asymmetric = True
    return asymmetric

def peak_profile(x, params, j):
    # Line of peak j from its 4 fit parameters (amp, center, sigma, eta or tail): gauss_exp for the peaks in
    # ASYMMETRIC_PEAKS (config), pseudo_voigt for every other peak
    if is_asymmetric(j):
        return gauss_exp(x, *params)
    return pseudo_voigt(x, *params)

def line_area(params, j):
    # Integrated intensity J of peak j (its area over all energies) at one power, and how J changes with each of its
    # 4 parameters (for the uncertainties, see peak_uncertainties)
    #   pseudo_voigt: the Gaussian part integrates to sigma * sqrt(2 pi), the Lorentzian part to pi * gamma, gamma = sigma * sqrt(2 ln 2)
    #   gauss_exp: the Gaussian up to where the tail starts, sigma * sqrt(pi / 2) * (1 + erf(k / sqrt(2))), plus the tail,
    #              tail * exp(-k^2 / 2), with k = sigma / tail
    amp, center, sigma, shape = params
    if is_asymmetric(j):
        k = sigma / shape
        core = np.sqrt(np.pi / 2) * (1 + erf(k / np.sqrt(2)))
        end = np.exp(-k**2 / 2)
        area = amp * (sigma * core + shape * end)
        grad = np.array([sigma * core + shape * end, 0.0, amp * core, amp * end])
    else:
        eta = shape
        area = amp * sigma * ((1 - eta) * np.sqrt(2 * np.pi) + eta * np.pi * np.sqrt(2 * np.log(2)))
        k_g = np.sqrt(2 * np.pi)             # Area of the Gaussian part per amp and sigma
        k_l = np.pi * np.sqrt(2 * np.log(2)) # Same for the Lorentzian part
        per_amp_sigma = (1 - eta) * k_g + eta * k_l
        grad = np.array([sigma * per_amp_sigma, 0.0, amp * per_amp_sigma, amp * sigma * (k_l - k_g)])
    return area, grad

def peak_area(fits):
    # Integrated intensity J of every peak at every power [power, peak] (see line_area), from fits [power, peak, parameter]
    n_pow, n = fits.shape[0], fits.shape[1]
    areas = np.zeros((n_pow, n))
    for k in range(0, n_pow):
        for j in range(0, n):
            areas[k, j] = line_area(fits[k, j], j)[0]
    return areas

def peak_uncertainties(fits, peak_cov):
    # Uncertainty of every peak's area J and centre, [power, peak] each, from the covariance of its (amp, center, sigma,
    # eta): fit_joint's, or spectrum_covariance's without the joint fit. The area's uncertainty carries amp, sigma and
    # eta through peak_area, correlations included, so two peaks that trade area between them get large uncertainties.
    # Also the covariance of each peak's areas between powers [peak, power, power], for the exponent's uncertainty
    # (see local_exponent): its diagonal is area_errs^2
    # fits: [power, peak, parameter] (amp, center, sigma, eta or tail); peak_cov: [power, power, peak, 4, 4], NaN = no uncertainty
    n_pow, n = fits.shape[0], fits.shape[1]

    # How J changes with (amp, center, sigma, eta or tail), at every power and peak (see line_area)
    grad = np.zeros((n_pow, n, 4))
    for k in range(0, n_pow):
        for j in range(0, n):
            grad[k, j] = line_area(fits[k, j], j)[1]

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

def spectrum_covariance(x, fits, noise):
    # Covariance of every peak's (amp, center, sigma, eta) between every two powers, [power, power, peak, 4, 4], for fits
    # that treat every spectrum on its own (fit_free and fit_locked, i.e. JOINT_FIT off; with the joint fit, fit_joint
    # gives the covariance). Two spectra fit on their own share no parameters, so every block between two different
    # powers is 0. Within one spectrum:
    # C = (D^T W D)^-1 per spectrum, with D how the fitted spectrum changes with every parameter at every point (exact
    # derivatives, see pseudo_voigt_derivs) and W = 1 / noise^2 at every point. Faint or overlapping peaks get large
    # uncertainties here, since every spectrum picks its own widths
    # Peaks below the detection limit (DETECTION_SNR in config) measure nothing but their height: their center, sigma
    # and eta are left out of C (it could not be inverted otherwise) and their block stays NaN
    # x: energy axis; fits: [power, peak, parameter] (amp, center, sigma, eta); noise: one per power
    n_pow, n = fits.shape[0], fits.shape[1]
    x_mid = 0.5 * (x.min() + x.max()) # Middle of the energy axis, where background() measures the slope from

    peak_cov = np.zeros((n_pow, n_pow, n, 4, 4))
    for k in range(0, n_pow):
        # D: one column per free parameter; col[j, p] is where peak j's parameter p sits (-1 = left out)
        cols = []
        col = np.full((n, 4), -1)
        for j in range(0, n):
            amp = fits[k, j, 0]
            derivs = peak_profile_derivs(x, fits[k, j], j) # d_amp, d_center, d_sigma, d_eta (or d_tail)
            detected = amp >= cfg.DETECTION_SNR * noise[k]
            for p in range(0, 4):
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
            peak_cov[k, k, j] = C[np.ix_(col[j], col[j])]

    return peak_cov

def background(x, offset, slope):
    # Straight-line background under the peaks, fitted together with them in every fit: offset is its height at the
    # middle of the energy axis, slope its change per eV. Measured from the middle, so offset and slope don't trade off
    # against each other in the fit
    return offset + slope * (x - 0.5 * (x.min() + x.max()))

def slope_limit(x, y):
    # Fit limit on the background slope: the line may rise or fall by at most 10% of the spectrum's max from the middle
    # of the energy axis to either end
    return 0.10 * np.max(y) / (0.5 * (x.max() - x.min()))

def pseudo_voigt_derivs(x, amp, center, sigma, eta):
    # How pseudo_voigt changes with each of its parameters (exact derivatives), used by fit_joint
    u = x - center
    g = np.exp(-u**2 / (2 * sigma**2))     # Gaussian
    gamma = sigma * np.sqrt(2 * np.log(2)) # Gaussian HWHM
    l = gamma**2 / (u**2 + gamma**2)       # Lorentzian with Gaussian FWHM

    d_amp = eta * l + (1 - eta) * g
    d_center = amp * (eta * 2 * u * l**2 / gamma**2 + (1 - eta) * g * u / sigma**2)
    d_sigma = amp * (eta * 2 * u**2 * l**2 / (gamma**2 * sigma) + (1 - eta) * g * u**2 / sigma**3)
    d_eta = amp * (l - g)
    return d_amp, d_center, d_sigma, d_eta

def gauss_exp_derivs(x, amp, center, sigma, tail):
    # How gauss_exp changes with each of its parameters (exact derivatives), same order as pseudo_voigt_derivs.
    # Core (Gaussian): as for any Gaussian, and the tail does not change it. Tail: amp * exp(sigma^2 / (2 tail^2) - u / tail)
    u = x - center
    in_tail = u > sigma**2 / tail
    core = np.exp(-u**2 / (2 * sigma**2))
    expo = np.exp(np.minimum(sigma**2 / (2 * tail**2) - u / tail, 0.0))

    d_amp = np.where(in_tail, expo, core)
    d_center = amp * np.where(in_tail, expo / tail, core * u / sigma**2)
    d_sigma = amp * np.where(in_tail, expo * sigma / tail**2, core * u**2 / sigma**3)
    d_tail = amp * np.where(in_tail, expo * (u / tail**2 - sigma**2 / tail**3), 0.0)
    return d_amp, d_center, d_sigma, d_tail

def peak_profile_derivs(x, params, j):
    # Exact derivatives of peak_profile: gauss_exp_derivs or pseudo_voigt_derivs, as for the line itself
    if is_asymmetric(j):
        return gauss_exp_derivs(x, *params)
    return pseudo_voigt_derivs(x, *params)

def shape_bounds(j):
    # Fit limits on peak j's 4th parameter: ETA_BOUNDS for a pseudo_voigt, TAIL_BOUNDS for a gauss_exp (see config)
    if is_asymmetric(j):
        return cfg.TAIL_BOUNDS
    return cfg.ETA_BOUNDS

def auto_guesses(x, y, n, offsets, ref_pos):
    # Places the peak template on the raw data and returns starting values and bounds for n free peaks
    # Only used for a sample's first (highest power) fit, every lower power starts from its positions (see fit_locked)

    # ==========================================
    # Settings
    # ==========================================

    deg = 60 # Degree of Chebyshev polynomial fit

    min_snr = 3          # A feature must stand this many noise units above the baseline to count as a peak
    min_sep = 0.004      # Minimum peak separation (eV)
    search = cfg.TEMPLATE_SEARCH    # How far the whole template may slide to line up with the data (eV), see config
    template_tol = cfg.TEMPLATE_TOL # How far a center may stray from its template position (eV), see config

    max_shift = cfg.FIRST_FIT_SHIFT # How far a center may move from its template position (eV), see config
    min_gap = cfg.MIN_GAP           # Neighbouring centers never get closer than this (eV), see config

    match_tol    = 0.004            # Start on a detected feature if it lies within this (eV)
    amp_start    = 0.7              # Start amplitudes below the curve height, since neighbours overlap
    sigma_start  = 0.005            # Starting width when there is no detected feature to measure (eV)
    sigma_range  = (0.003, 0.008)   # Clip for widths measured from the curvature (eV)
    sigma_bounds = cfg.SIGMA_BOUNDS # Fit limits on sigma (eV), see config
    eta_start    = 0.2              # Start mostly Gaussian
    tail_start   = cfg.TAIL_START   # Start of every asymmetric peak's tail (eV), see config. Limits on eta / tail: see shape_bounds

    offsets = np.asarray(offsets, dtype=float) / 1000.0
    if len(offsets) != n:
        raise ValueError(f"auto_guesses(): guess has {len(offsets)} peaks but n_peaks = {n}")

    # ==========================================
    # Polynomial Fit & Derivative feature finder
    # ==========================================

    # Local, second order polynomial smoothing about 5 point intervals
    y_s = savgol_filter(y, 5, 2)

    # Chebyshev polynomial fit
    P = Chebyshev.fit(x, y_s, deg)
    d1 = P.deriv()
    d2 = d1.deriv()
    d3 = d2.deriv()
    d4 = d3.deriv()

    def real_roots(poly):
        # Takes the real part of roots where the imaginary part is near zero
        r = poly.roots()
        r = r[np.abs(r.imag) < 1e-9].real

        # Return roots within data range
        return r[(r > x.min()) & (r < x.max())]

    noise = noise_level(y)

    # Threshold to define a minimum peak height: min_snr noise units above the baseline
    baseline = np.median(y[:20])
    top = y_s.max() - baseline
    tall_enough = lambda c: P(c) - baseline > min_snr * noise

    # Maxima which are above the min height
    maxima = [c for c in real_roots(d1) if d2(c) < 0 and tall_enough(c)]

    # Maxima in shoulders of found maxima, filtering existing maxima
    shoulders = [c for c in real_roots(d3)
                if d4(c) > 0 and d2(c) < 0 and tall_enough(c)
                and all(abs(c - m) > min_sep for m in maxima)]

    features = np.array(sorted(maxima + shoulders))

    # ==========================================
    # Placing the Template
    # ==========================================

    # Slide the whole template in 0.2 meV steps and keep the shift where its peaks sit closest to the detected
    # features; each peak's distance is capped at match_tol so one missing feature cannot dominate.
    # Shifts are tried smallest first, so a tie keeps the template where it is
    shifts = np.arange(-search, search + 1e-9, 0.0002)
    shifts = shifts[np.argsort(np.abs(shifts))]

    best_shift = 0.0
    best_cost = np.inf
    for shift in shifts:
        cost = 0.0
        for t in ref_pos + offsets + shift:
            if len(features) > 0:
                cost += min(np.min(np.abs(features - t)), match_tol)
            else:
                cost += match_tol
        if cost < best_cost:
            best_cost = cost
            best_shift = shift

    template = ref_pos + offsets + best_shift
    centres = template.copy()

    # Define window positions,
    half_gaps = np.maximum(np.diff(centres) / 2 - min_gap / 2, 0.0005)                # Half gaps between each center, taking into account the min peak separation
    win_lo = np.maximum(centres - np.minimum(max_shift, np.r_[max_shift, half_gaps]), # Lowest allowed energy for each peak
                        template - template_tol)
    win_hi = np.minimum(centres + np.minimum(max_shift, np.r_[half_gaps, max_shift]),
                        template + template_tol)
    win_hi = np.maximum(win_hi, win_lo + 0.0005)                                      # Highest allowed energy for each peak

    # ==========================================
    # Starting Values & Bounds
    # ==========================================

    p0, lo, hi = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
    for j in range(n):
        # Start on a detected feature inside the window, if one is close enough
        inside = [c for c in features
                  if win_lo[j] < c < win_hi[j] and abs(c - centres[j]) <= match_tol]
        cen = min(inside, key=lambda c: abs(c - centres[j])) if inside else centres[j]

        height = max(P(cen) - baseline, 0.01 * top)
        if inside and d2(cen) < 0:
            # For a Gaussian peak, y'' at the center = -height / sigma^2
            sigma = float(np.clip(np.sqrt(height / -d2(cen)), *sigma_range))
        else:
            sigma = sigma_start

        shape_start = eta_start
        if is_asymmetric(j):
            shape_start = tail_start
        shape_lo, shape_hi = shape_bounds(j)

        p0[j] = [amp_start * height, cen, sigma, shape_start]
        # Amplitude may go to 0: a peak can fade out at low power and keep its index
        lo[j] = [0.0,           win_lo[j], sigma_bounds[0], shape_lo]
        hi[j] = [1.5 * y.max(), win_hi[j], sigma_bounds[1], shape_hi]
    off_lo, off_hi = -0.05 * y.max(), 0.10 * y.max()

    # Keep every guess strictly inside its bounds (curve_fit rejects it otherwise)
    p0 = np.clip(p0, lo + 1e-12, hi - 1e-12)
    off = (float(np.clip(baseline, off_lo + 1e-12, off_hi - 1e-12)), off_lo, off_hi)
    return p0, lo, hi, off

def fit_free(x, y, n, offsets, ref_pos):
    # First fit of a sample (highest power): four free parameters for each peak (amp, center, sigma, eta or tail),
    # plus the background's offset and slope (see background())

    # p0, lo, hi: n x 4 (amp, center, sigma, eta or tail per peak); off: (start, lower, upper)
    p0, lo, hi, (off0, off_lo, off_hi) = auto_guesses(x, y, n, offsets, ref_pos)
    slope_max = slope_limit(x, y) # The slope starts flat (0)

    def model(x, *q):
        # curve_fit works on a flat list: q = (4 values per peak, row by row, then the offset and the slope)
        pk = np.array(q[:-2]).reshape(n, 4)
        y_fit = background(x, q[-2], q[-1])
        for j in range(0, n):
            y_fit += peak_profile(x, pk[j], j) # amp, center, sigma, eta or tail
        return y_fit

    q, _ = curve_fit(model, x, y,
                     p0=np.r_[p0.ravel(), off0, 0.0],
                     bounds=(np.r_[lo.ravel(), off_lo, -slope_max], np.r_[hi.ravel(), off_hi, slope_max]),
                     maxfev=50000)

    peaks = np.array(q[:-2], dtype=float).reshape(n, 4)
    offset = float(q[-2])
    slope = float(q[-1])

    return peaks, offset, slope

def fit_locked(x, y, pattern, prev, prev_slope):
    # Fit at a lower power: every peak starts where it sat at the next higher power and moves on its own, nothing is
    # shared between peaks. The only tie to the sample's first fit (pattern) is that no peak may move further than
    # max_shift from its position there, so it cannot take its neighbour's place, and no two neighbours may come closer
    # than min_gap. Amplitudes, widths and eta (or tail) stay free. The background's offset and slope are fitted along with the peaks
    # pattern: the first (highest power) fit, n x 4; prev: the previous (next higher) power's fit, n x 4; prev_slope: its slope

    # ==========================================
    # Settings
    # ==========================================

    max_shift    = cfg.MAX_SHIFT    # Largest move of a peak away from its first-fit position (eV), see config
    min_gap      = cfg.MIN_GAP      # Neighbouring centers never get closer than this (eV), see config
    amp_start    = 0.7              # Start amplitudes below the curve height, since neighbours overlap
    sigma_bounds = cfg.SIGMA_BOUNDS # Fit limits on sigma (eV), see config. Limits on eta / tail: see shape_bounds

    n = pattern.shape[0]
    centres = pattern[:, 1]

    # ==========================================
    # Starting Values & Bounds
    # ==========================================

    # Center windows: max_shift either side of the first-fit position, but never past the point halfway to a neighbour
    # (first-fit positions) minus min_gap / 2, so two neighbours can never come closer than min_gap
    c_lo = centres - max_shift
    c_hi = centres + max_shift
    for j in range(0, n - 1):
        mid = 0.5 * (centres[j] + centres[j + 1])
        c_hi[j] = min(c_hi[j], mid - min_gap / 2)
        c_lo[j + 1] = max(c_lo[j + 1], mid + min_gap / 2)

    # Smoothed curve, baseline and height, as in auto_guesses
    y_s = savgol_filter(y, 5, 2)
    baseline = np.median(y[:20])
    top = y_s.max() - baseline

    p0, lo, hi = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4))
    for j in range(n):
        # Center, width and eta (or tail) from the previous power, amplitude from the curve height at that center
        height = max(np.interp(prev[j, 1], x, y_s) - baseline, 0.01 * top)
        shape_lo, shape_hi = shape_bounds(j)

        p0[j] = [amp_start * height, prev[j, 1], prev[j, 2], prev[j, 3]]
        lo[j] = [0.0,           c_lo[j], sigma_bounds[0], shape_lo]
        hi[j] = [1.5 * y.max(), c_hi[j], sigma_bounds[1], shape_hi]
    off_lo, off_hi = -0.05 * y.max(), 0.10 * y.max()
    slope_max = slope_limit(x, y)

    # Keep every guess strictly inside its bounds (curve_fit rejects it otherwise)
    p0 = np.clip(p0, lo + 1e-12, hi - 1e-12)
    off0 = float(np.clip(baseline, off_lo + 1e-12, off_hi - 1e-12))
    slope0 = float(np.clip(prev_slope, -slope_max + 1e-12, slope_max - 1e-12)) # Slope starts from the previous power's

    # ==========================================
    # Fit
    # ==========================================

    def model(x, *q):
        # curve_fit works on a flat list: q = (4 values per peak, row by row, then the offset and the slope)
        pk = np.array(q[:-2]).reshape(n, 4)
        y_fit = background(x, q[-2], q[-1])
        for j in range(0, n):
            y_fit += peak_profile(x, pk[j], j) # amp, center, sigma, eta or tail
        return y_fit

    # x_scale='jac' lets the optimizer handle amplitudes (~1e5) and centers/widths (~1e-3) on equal footing;
    # without it about 1 fit in 10 stopped early in a bad spot
    q, _ = curve_fit(model, x, y,
                     p0=np.r_[p0.ravel(), off0, slope0],
                     bounds=(np.r_[lo.ravel(), off_lo, -slope_max], np.r_[hi.ravel(), off_hi, slope_max]),
                     maxfev=50000, x_scale='jac')

    peaks = np.array(q[:-2], dtype=float).reshape(n, 4)
    offset = float(q[-2])
    slope = float(q[-1])

    return peaks, offset, slope

def fit_each_power(x, spectra):
    # Fits every power of a sample on its own, from the highest power down: the brightest spectrum gives the most
    # reliable first fit (fit_free, template from config), and its peak positions (the pattern) are where every lower
    # power starts; each peak may then move on its own, up to MAX_SHIFT (config, see fit_locked). The starting point of
    # fit_joint; also used by monte_carlo_covariance, so the synthetic copies go through exactly the same fits
    # spectra: one y array per power, low -> high
    # Returns fits [power, peak, parameter] (amp, center, sigma, eta or tail) and one background offset and slope per power
    n_pow = len(spectra)
    fits = [None] * n_pow
    offsets = [None] * n_pow
    slopes = [None] * n_pow

    pattern = None
    prev = None
    prev_slope = None

    for k in range(n_pow - 1, -1, -1):
        if pattern is None:
            peaks, offset, slope = fit_free(x, spectra[k], cfg.N_PEAKS, cfg.PEAK_OFFSETS, cfg.REF_POS)
            pattern = peaks
        else:
            peaks, offset, slope = fit_locked(x, spectra[k], pattern, prev, prev_slope)
        prev = peaks
        prev_slope = slope

        # Store at index k, so results stay in low -> high power order
        fits[k] = peaks
        offsets[k] = offset
        slopes[k] = slope

    return np.array(fits), offsets, slopes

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

def fit_joint(x, spectra, powers, fits, offsets, slopes, curv_weight, methods):
    # Refits every power of a sample at once, starting from the one-at-a-time fits (fit_free, then fit_locked).
    # Shared by all powers: the peak pattern (one center per peak) and each peak's sigma and eta, which may only
    # change smoothly with power (straight lines in log(power) between a few knots). Per power and peak: the amplitude
    # and the peak's own shift (each peak's shift at the highest power is fixed at 0, its pattern center plays that
    # part); per power: the background's offset and slope. Nothing is shared between peaks. The bright spectra then pin
    # down the line shapes for the faint ones, instead of every power picking its own widths. Neighbouring peaks are
    # kept min_gap apart at every power
    # spectra: one y array per power, low -> high; powers: mW; fits: [power, peak, parameter], offsets and slopes: one per power
    # curv_weight: how much the curvature (see curvature()) counts next to the spectrum itself, 0 = not at all
    # methods: how the covariance is estimated, a list of "linearized" and / or "monte-carlo" (UNCERTAINTY in config, both
    # for FIT_ASSESSMENT; see Uncertainties below), empty for none (monte_carlo_covariance's own refits)
    # Returns the new fits, offsets and slopes, and for each method the covariance of every peak's (amp, center, sigma,
    # eta or tail) between every two powers [power, power, peak, 4, 4], as {method: covariance} (see peak_uncertainties)
    # For the asymmetric peaks (ASYMMETRIC_PEAKS in config) everything said about eta here holds for their tail

    # ==========================================
    # Settings
    # ==========================================

    n_knots      = 3                # Sigma and eta are set at this many powers, evenly spaced in log(power). 2 = one straight line
    max_move     = cfg.MAX_MOVE     # How far a pattern center may move from the first fit (eV), see config
    max_shift    = cfg.MAX_SHIFT    # Largest shift of a peak away from its highest-power position (eV), see config
    sigma_bounds = cfg.SIGMA_BOUNDS # Fit limits on sigma (eV), see config. Limits on eta / tail: see shape_bounds
    max_steps    = 200              # Optimizer gives up after this many steps
    knot_tie     = 1.0              # Ties each peak's neighbouring knots together: a 1 meV step in sigma (or 0.1 in eta, 1 meV in a tail)
                                    # costs as much as a misfit of one noise unit at one point. A measured peak never notices,
                                    # but a peak that is missing at some powers would otherwise let its knots there run to a limit
    shift_tie    = 1.0              # Same for each peak's shift from one power to the next: a 1 meV step costs as much as one
                                    # noise unit at one point. Changes nothing for a measured peak (fit identical to 3 digits),
                                    # but a missing one stays where its neighbouring powers put it instead of drifting to max_shift
    min_gap      = cfg.MIN_GAP      # Neighbouring peaks never get closer than this at any power (eV), see config
    gap_weight   = 100.0            # How hard min_gap holds: every 0.01 meV a pair comes inside it costs as much as a misfit of
                                    # one noise unit at one point. A penalty, not a limit, because a peak's position here is two
                                    # parameters (pattern center + shift). Pairs it holds are printed with the limits
    misfit_scale = True             # Linearized covariance: count a spectrum's leftover misfit as extra noise where it is above
                                    # the noise (line-shape misfit; with NOISE_WEIGHTS = "spectrum" also the shot noise on bright
                                    # spectra), so its uncertainties grow to match
    weights      = getattr(cfg, "NOISE_WEIGHTS", "spectrum") # What each point's misfit is divided by, see config. Missing = "spectrum"

    if weights != "spectrum" and weights != "point":
        raise ValueError(f'NOISE_WEIGHTS (config) must be "spectrum" or "point", not {weights!r}')

    y_all = np.array(spectra) # [power, point]
    n_pow, n_pts = y_all.shape
    n = fits.shape[1]
    top = n_pow - 1           # Highest power, every shift is measured from it
    pattern = fits[top, :, 1]
    x_mid = 0.5 * (x.min() + x.max()) # Middle of the energy axis, where background() measures the slope from

    # Step that costs as much as one noise unit in the knot tie (see knot_tie), for each peak's eta or tail
    shape_unit = np.zeros(n)
    for j in range(0, n):
        if is_asymmetric(j):
            shape_unit[j] = 0.001 # 1 meV of tail
        else:
            shape_unit[j] = 0.1   # 0.1 in eta

    # Noise of each spectrum (its dark noise, see noise_level), for the limit printouts and the starting widths below
    noise = np.zeros(n_pow)
    for k in range(0, n_pow):
        noise[k] = noise_level(y_all[k])

    # Noise at every point [power, point]: each point's misfit is divided by it, so each point counts by its own signal to
    # noise (NOISE_WEIGHTS in config):
    #   "spectrum" - the spectrum's noise above at every point
    #   "point"    - the noise at that point, which grows under the bright peaks (shot noise, up to ~4x the dark noise at
    #                the peak tops), measured from the one-at-a-time fits this fit starts from (see point_noise) and held
    #                fixed while fitting. With "spectrum" the peak tops count up to ~20x too much next to the wings, tails
    #                and valleys, where the line shapes, the background and overlapping peaks get decided
    noise_pts = np.zeros((n_pow, n_pts))
    for k in range(0, n_pow):
        if weights == "point":
            signal = np.zeros(n_pts)
            for j in range(0, n):
                signal += peak_profile(x, fits[k, j], j)
            y_fit = background(x, offsets[k], slopes[k]) + signal
            noise_pts[k] = point_noise(y_all[k], y_fit, signal)
        else:
            noise_pts[k] = noise[k]

    # ==========================================
    # Width Knots
    # ==========================================

    # sigma at power k = knot_w[k] @ (sigma at each knot), a straight line in log(power) between neighbouring knots
    log_p = np.log10(powers)
    knots = np.linspace(log_p.min(), log_p.max(), n_knots)
    knot_w = np.zeros((n_pow, n_knots))
    for m in range(0, n_knots):
        e = np.zeros(n_knots)
        e[m] = 1.0
        knot_w[:, m] = np.interp(log_p, knots, e)

    # ==========================================
    # Starting Values & Bounds
    # ==========================================

    # curve_fit works on a flat list, built here in blocks:
    # centers (n) | sigma knots (n x n_knots) | eta knots (n x n_knots) | amps (n_pow x n) | shifts ((n_pow - 1) x n) | offsets (n_pow) | slopes (n_pow)
    p0, lo, hi = [], [], []

    # Pattern centers, may move a little now that every power has a say
    p0.append(pattern)
    lo.append(pattern - max_move)
    hi.append(pattern + max_move)

    # Sigma and eta knots: start on a straight line through the one-at-a-time values, faint peaks counting less
    sigma0 = np.zeros((n, n_knots))
    eta0 = np.zeros((n, n_knots))
    for j in range(0, n):
        w = np.sqrt(np.maximum(fits[:, j, 0], 0.0) / noise) + 1e-6
        sigma0[j] = np.polyval(np.polyfit(log_p, fits[:, j, 2], 1, w=w), knots)
        eta0[j] = np.polyval(np.polyfit(log_p, fits[:, j, 3], 1, w=w), knots)
    p0.append(sigma0.ravel())
    lo.append(np.full(n * n_knots, sigma_bounds[0]))
    hi.append(np.full(n * n_knots, sigma_bounds[1]))
    p0.append(eta0.ravel())
    for j in range(0, n):
        shape_lo, shape_hi = shape_bounds(j)
        lo.append(np.full(n_knots, shape_lo))
        hi.append(np.full(n_knots, shape_hi))

    # Amplitudes, one per power and peak
    p0.append(fits[:, :, 0].ravel())
    lo.append(np.zeros(n_pow * n))
    hi.append(np.repeat(1.5 * y_all.max(axis=1), n))

    # Shifts, one per peak at every power but the highest
    p0.append((fits[:top, :, 1] - pattern).ravel())
    lo.append(np.full(top * n, -max_shift))
    hi.append(np.full(top * n, max_shift))

    # Offsets, one per power
    p0.append(np.array(offsets))
    lo.append(-0.05 * y_all.max(axis=1))
    hi.append(0.10 * y_all.max(axis=1))

    # Background slopes, one per power
    slope_max = np.zeros(n_pow)
    for k in range(0, n_pow):
        slope_max[k] = slope_limit(x, y_all[k])
    p0.append(np.array(slopes))
    lo.append(-slope_max)
    hi.append(slope_max)

    p0 = np.concatenate(p0)
    lo = np.concatenate(lo)
    hi = np.concatenate(hi)

    # Keep every guess strictly inside its bounds (curve_fit rejects it otherwise)
    p0 = np.clip(p0, lo + 1e-12, hi - 1e-12)

    # Where each block starts in the flat list
    i_sigma = n
    i_eta = i_sigma + n * n_knots
    i_amp = i_eta + n * n_knots
    i_shift = i_amp + n_pow * n
    i_off = i_shift + top * n
    i_slope = i_off + n_pow
    n_par = i_slope + n_pow

    def unpack(q):
        # Flat list -> centers, sigma [power, peak], eta [power, peak], amps [power, peak], shifts [power, peak], offsets, slopes
        q = np.asarray(q)
        centers = q[:i_sigma]
        sigma = knot_w @ q[i_sigma:i_eta].reshape(n, n_knots).T
        eta = knot_w @ q[i_eta:i_amp].reshape(n, n_knots).T
        amps = q[i_amp:i_shift].reshape(n_pow, n)
        shifts = np.r_[q[i_shift:i_off].reshape(top, n), np.zeros((1, n))] # Highest power last, fixed at 0
        offs = q[i_off:i_slope]
        slps = q[i_slope:]
        return centers, sigma, eta, amps, shifts, offs, slps

    # ==========================================
    # Fit
    # ==========================================

    def model(x, *q):
        centers, sigma, eta, amps, shifts, offs, slps = unpack(q)
        y_fit = np.zeros((n_pow, n_pts))
        for k in range(0, n_pow):
            y_fit[k] = background(x, offs[k], slps[k])
            for j in range(0, n):
                y_fit[k] += peak_profile(x, (amps[k, j], centers[j] + shifts[k, j], sigma[k, j], eta[k, j]), j)
        if curv_weight > 0:
            return np.r_[y_fit.ravel(), curv_weight * curvature(y_fit).ravel()]
        return y_fit.ravel()

    # What the model is compared to: every spectrum one after another (then their curvatures), each point weighted by its
    # noise (noise_pts above, the curvatures get the same)
    target = y_all.ravel()
    target_noise = noise_pts.ravel()
    if curv_weight > 0:
        target = np.r_[target, curv_weight * curvature(y_all).ravel()]
        target_noise = np.r_[target_noise, target_noise]

    def gap_violation(q):
        # How far each pair of neighbouring peaks is inside min_gap at each power (0 if far enough apart), [power, pair]
        centers, sigma, eta, amps, shifts, offs, slps = unpack(q)
        positions = centers + shifts # [power, peak]
        return np.maximum(0.0, min_gap - np.diff(positions, axis=1))

    def residuals(q):
        # Misfit at every point in noise units: what least_squares minimises (sum of squares)
        misfit = (model(x, *q) - target) / target_noise

        # Then the knot tie: every step from one knot to the next, for sigma (in meV) and eta (in 0.1; a tail in meV)
        sigma_k = q[i_sigma:i_eta].reshape(n, n_knots)
        eta_k = q[i_eta:i_amp].reshape(n, n_knots)
        steps = np.r_[np.diff(sigma_k, axis=1).ravel() / 0.001, (np.diff(eta_k, axis=1) / shape_unit[:, None]).ravel()]

        # And the shift tie: every step of a peak's shift from one power to the next (in meV), up to the highest power's 0
        shift_k = np.r_[q[i_shift:i_off].reshape(top, n), np.zeros((1, n))]
        shift_steps = np.diff(shift_k, axis=0).T.ravel() / 0.001 # Peak by peak, low -> high power

        # And the gap penalty: how far each neighbouring pair is inside min_gap (in meV), power by power
        gaps = gap_violation(q).ravel()

        return np.r_[misfit, knot_tie * steps, shift_tie * shift_steps, gap_weight * gaps / 0.001]

    def jacobian(q):
        # How every residual changes with every parameter, from the exact derivatives (peak_profile_derivs).
        # Much faster than letting least_squares nudge each parameter in turn. Built as [power, parameter, point]
        centers, sigma, eta, amps, shifts, offs, slps = unpack(q)
        jac = np.zeros((n_pow, n_par, n_pts))
        for k in range(0, n_pow):
            jac[k, i_off + k] = 1.0
            jac[k, i_slope + k] = x - x_mid
            for j in range(0, n):
                d_amp, d_center, d_sigma, d_eta = peak_profile_derivs(x, (amps[k, j], centers[j] + shifts[k, j], sigma[k, j], eta[k, j]), j)

                jac[k, j] += d_center                       # Pattern center j
                if k != top:
                    jac[k, i_shift + k * n + j] = d_center  # Peak j's own shift at this power
                for m in range(0, n_knots):
                    jac[k, i_sigma + j * n_knots + m] = d_sigma * knot_w[k, m]
                    jac[k, i_eta + j * n_knots + m] = d_eta * knot_w[k, m]
                jac[k, i_amp + k * n + j] = d_amp

        # Same layout as the residuals: every spectrum one after another (then their curvatures), one column per parameter
        rows = jac.transpose(0, 2, 1).reshape(n_pow * n_pts, n_par)
        if curv_weight > 0:
            rows_c = curv_weight * curvature(jac).transpose(0, 2, 1).reshape(n_pow * n_pts, n_par)
            rows = np.r_[rows, rows_c]
        rows = rows / target_noise[:, None]

        # Knot tie rows, same order as in residuals(): each step is (knot m + 1) - (knot m)
        tie = np.zeros((2 * n * (n_knots - 1), n_par))
        row = 0
        for j in range(0, n):
            for m in range(0, n_knots - 1):
                tie[row, i_sigma + j * n_knots + m] = -knot_tie / 0.001
                tie[row, i_sigma + j * n_knots + m + 1] = knot_tie / 0.001
                row += 1
        for j in range(0, n):
            for m in range(0, n_knots - 1):
                tie[row, i_eta + j * n_knots + m] = -knot_tie / shape_unit[j]
                tie[row, i_eta + j * n_knots + m + 1] = knot_tie / shape_unit[j]
                row += 1

        # Shift tie rows, same order as in residuals(): each step is (power k + 1) - (power k), the highest power's shift is fixed
        shift_rows = np.zeros((n * top, n_par))
        row = 0
        for j in range(0, n):
            for k in range(0, top):
                shift_rows[row, i_shift + k * n + j] = -shift_tie / 0.001
                if k + 1 < top:
                    shift_rows[row, i_shift + (k + 1) * n + j] = shift_tie / 0.001
                row += 1

        # Gap rows, same order as in residuals(), only for pairs inside min_gap: the penalty grows with
        # min_gap - (position j + 1 - position j), and each position is pattern center + shift (the highest power's shift is fixed)
        viol = gap_violation(q)
        gap_rows = np.zeros((n_pow * (n - 1), n_par))
        row = 0
        for k in range(0, n_pow):
            for j in range(0, n - 1):
                if viol[k, j] > 0:
                    gap_rows[row, j] = gap_weight / 0.001
                    gap_rows[row, j + 1] = -gap_weight / 0.001
                    if k != top:
                        gap_rows[row, i_shift + k * n + j] = gap_weight / 0.001
                        gap_rows[row, i_shift + k * n + j + 1] = -gap_weight / 0.001
                row += 1

        return np.r_[rows, tie, shift_rows, gap_rows]

    result = least_squares(residuals, p0, jac=jacobian, bounds=(lo, hi), x_scale='jac', max_nfev=max_steps)
    q = result.x

    # ==========================================
    # Limit Check
    # ==========================================

    # A parameter sitting on its limit means either the limit or the fit logic is wrong, so every one is printed.
    # eta is left out: 0 (pure Gaussian) and 1 (pure Lorentzian) are the ends of the line shape itself, not limits we chose.
    # So is a tail at its low end (no tail, a plain Gaussian), but a tail at its high end is printed.
    # Amplitudes only count at the top: an amplitude of 0 just means the peak has faded out at that power

    def at_limit(p):
        # True if parameter p is within 0.1% of its range from either end
        tol = 1e-3 * (hi[p] - lo[p])
        return q[p] - lo[p] < tol or hi[p] - q[p] < tol

    centers, sigma, eta, amps, shifts, offs, slps = unpack(q)
    for j in range(0, n):
        if at_limit(j):
            print(f"    Limit: peak {j + 1} center moved {1000 * (centers[j] - pattern[j]):+.1f} meV from the first fit (MAX_MOVE)")
        for m in range(0, n_knots):
            p = i_sigma + j * n_knots + m
            if at_limit(p):
                # Best signal to noise of this peak at the powers this knot mostly sets: below ~3 the peak is
                # not really there, so nothing measures its width and the limit hit does not matter
                snr = 0.0
                for k in range(0, n_pow):
                    if knot_w[k, m] > 0.5:
                        snr = max(snr, amps[k, j] / noise[k])
                print(f"    Limit: peak {j + 1} sigma near {10**knots[m]:.0f} mW = {1000 * q[p]:.1f} meV (SIGMA_BOUNDS), "
                      f"peak height there up to {snr:.0f} x noise")
            p = i_eta + j * n_knots + m
            if is_asymmetric(j) and hi[p] - q[p] < 1e-3 * (hi[p] - lo[p]):
                print(f"    Limit: peak {j + 1} tail near {10**knots[m]:.0f} mW = {1000 * q[p]:.1f} meV (TAIL_BOUNDS)")
    for k in range(0, n_pow):
        for j in range(0, n):
            if k != top and at_limit(i_shift + k * n + j):
                print(f"    Limit: peak {j + 1} shift at {powers[k]:g} mW = {1000 * shifts[k, j]:+.1f} meV (MAX_SHIFT), "
                      f"peak height there {amps[k, j] / noise[k]:.0f} x noise")
        if at_limit(i_off + k):
            print(f"    Limit: offset at {powers[k]:g} mW")
        if at_limit(i_slope + k):
            print(f"    Limit: background slope at {powers[k]:g} mW")
        for j in range(0, n):
            p = i_amp + k * n + j
            if hi[p] - q[p] < 1e-3 * (hi[p] - lo[p]):
                print(f"    Limit: peak {j + 1} amplitude at {powers[k]:g} mW")

    # Neighbours held at min_gap count as on a limit too: there the two may really be one line split in two
    positions = centers + shifts
    for k in range(0, n_pow):
        for j in range(0, n - 1):
            gap = positions[k, j + 1] - positions[k, j]
            if gap < min_gap + 0.0001:
                print(f"    Limit: peaks {j + 1} and {j + 2} {1000 * gap:.1f} meV apart at {powers[k]:g} mW (MIN_GAP), "
                      f"peak heights there {amps[k, j] / noise[k]:.0f} / {amps[k, j + 1] / noise[k]:.0f} x noise")

    # Back to the usual layout: [power, peak, parameter] (amp, center, sigma, eta or tail), one offset and one slope per power
    new_fits = np.zeros((n_pow, n, 4))
    for k in range(0, n_pow):
        for j in range(0, n):
            new_fits[k, j] = [amps[k, j], centers[j] + shifts[k, j], sigma[k, j], eta[k, j]]

    # ==========================================
    # Uncertainties
    # ==========================================

    # Covariance of every peak's (amp, center, sigma, eta) between every two powers [power, power, peak, 4, 4], by each
    # method in methods (UNCERTAINTY in config; both for FIT_ASSESSMENT; none for monte_carlo_covariance's own refits):
    # "linearized" from how sharply the cost rises around this solution (right here), "monte-carlo" by refitting
    # synthetic copies of the sample through the whole fit chain (see monte_carlo_covariance)
    peak_covs = {}

    if "linearized" in methods:
        # Uncertainty of every parameter: C = (J^T J)^-1, with J the jacobian of every residual. The misfit rows are in
        # noise units already (W = 1 / noise^2); the knot, shift and gap rows count as extra measurements, so the shared
        # widths and the ties narrow the uncertainties just as they narrow the fit (a pair held at min_gap has its
        # separation fixed). Parameters on a limit are treated as free
        jac = jacobian(q)

        # Leftover misfit of each spectrum in noise units (1 = fits to the noise). Where it is above 1, that spectrum's rows
        # are scaled down by it, the same as raising its noise to the real scatter around the fit
        if misfit_scale:
            misfit = (model(x, *q) - target) / target_noise
            row_scale = np.ones(jac.shape[0])
            for k in range(0, n_pow):
                spread = max(1.0, np.sqrt(np.mean(misfit[k * n_pts:(k + 1) * n_pts]**2)))
                row_scale[k * n_pts:(k + 1) * n_pts] = 1.0 / spread
                if curv_weight > 0:
                    row_scale[(n_pow + k) * n_pts:(n_pow + k + 1) * n_pts] = 1.0 / spread # Its curvature rows too
            jac = jac * row_scale[:, None]

        # Each column is scaled to length 1 before inverting and scaled back after, so amplitudes (~1e5) and centers
        # (~1e-3 eV) don't ruin the inversion
        scale = np.linalg.norm(jac, axis=0)
        jac_s = jac / scale
        cov = np.linalg.inv(jac_s.T @ jac_s) / np.outer(scale, scale)

        # Covariance of every peak's (amp, center, sigma, eta) between every two powers k and k2: each is a fixed sum of fit
        # parameters (center = pattern center + shift, sigma and eta = knot_w-weighted knots), written as a_map[k] @ q, so
        # their covariance is a_map[k] @ C @ a_map[k2]^T. The blocks between two different powers are not 0: the shared
        # pattern centers, width knots and shift tie make a peak's errors at neighbouring powers move together, which
        # mostly cancels in the slope of log J vs log P (see local_exponent)
        peak_cov = np.zeros((n_pow, n_pow, n, 4, 4))
        for j in range(0, n):
            a_map = np.zeros((n_pow, 4, n_par))
            for k in range(0, n_pow):
                a_map[k, 0, i_amp + k * n + j] = 1.0
                a_map[k, 1, j] = 1.0
                if k != top:
                    a_map[k, 1, i_shift + k * n + j] = 1.0
                for m in range(0, n_knots):
                    a_map[k, 2, i_sigma + j * n_knots + m] = knot_w[k, m]
                    a_map[k, 3, i_eta + j * n_knots + m] = knot_w[k, m]
            for k in range(0, n_pow):
                a_cov = a_map[k] @ cov
                for k2 in range(0, n_pow):
                    peak_cov[k, k2, j] = a_cov @ a_map[k2].T
        peak_covs["linearized"] = peak_cov

    if "monte-carlo" in methods:
        peak_covs["monte-carlo"] = monte_carlo_covariance(x, spectra, powers, new_fits, offs, slps, curv_weight)

    return new_fits, list(offs), list(slps), peak_covs

def monte_carlo_covariance(x, spectra, powers, fits, offsets, slopes, curv_weight):
    # Covariance of every peak's (amp, center, sigma, eta or tail) between every two powers [power, power, peak, 4, 4],
    # from a full-chain Monte Carlo (parametric bootstrap): n_copies synthetic copies of the sample, each the fit plus
    # fresh noise of the size measured at every point (see point_noise), each refitted exactly as the real data is
    # (fit_each_power, then fit_joint). How far the copies' fits spread is how far the whole procedure's result moves
    # with the noise: the template slide, the high-to-low power path, the bounds and which of several equally good fits
    # it lands on all count, which the linearized covariance (small changes around one solution) cannot see.
    # Not covered: anything the model itself gets wrong (line shape, background), since the copies are made from it.
    # Peaks on a limit in most copies get too small a spread (the limit cuts it off); undetected peaks are cut later (main.py)
    # spectra: the measured spectra, low -> high power; fits, offsets, slopes: the joint fit to them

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
    if active_sample is None:
        raise ValueError("monte_carlo_covariance: no sample is set (call fitting.use_sample first), each sample needs its own noise")

    t_start = time.time()
    n_pow = len(spectra)
    n = fits.shape[1]

    # The fit to every power (noise-free) and the noise at every point of it, measured from the real residual
    clean = np.zeros((n_pow, len(x)))
    noise = np.zeros((n_pow, len(x)))
    for k in range(0, n_pow):
        signal = np.zeros_like(x)
        for j in range(0, n):
            signal += peak_profile(x, fits[k, j], j)
        clean[k] = background(x, offsets[k], slopes[k]) + signal
        noise[k] = point_noise(spectra[k], clean[k], signal)

    jobs = []
    for c in range(0, n_copies):
        jobs.append((x, clean, noise, powers, curv_weight, seed, active_sample, c))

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
    # (fit_each_power, then fit_joint without uncertainties). Returns its fits [power, peak, parameter], None if it failed
    x, clean, noise, powers, curv_weight, seed, sample, c = job

    rng = np.random.default_rng([seed, sample, c]) # Its own noise, the same every run, different in every sample
    y = clean + noise * rng.standard_normal(clean.shape)
    spectra = []
    for k in range(0, len(y)):
        spectra.append(y[k])

    try:
        with contextlib.redirect_stdout(io.StringIO()): # The copies' limit messages would bury the real fit's
            fits, offsets, slopes = fit_each_power(x, spectra)
            fits, offsets, slopes, _ = fit_joint(x, spectra, powers, fits, offsets, slopes, curv_weight, [])
    except Exception:
        return None
    return fits

# ==========================================
# Power Dependence
# ==========================================

def local_exponent(powers_mw, areas, area_cov, window):
    # Local power-law exponent alpha = d ln J / d ln P of every peak: slope of a straight line (log-log) through each run
    # of `window` neighbouring powers, placed at the run's centre power (geometric mean). NaN unless the peak is
    # detected at every power of the run. Its uncertainty carries the area uncertainties through the same straight line:
    # the slope is a weighted sum of the run's ln J values, so its variance is the sum over every two powers of the run
    # of weight * weight' * cov(J, J') / (J J'). The terms between two different powers matter: with the joint fit a
    # peak's area errors at neighbouring powers move together (shared widths and centers) and mostly cancel in the
    # slope. Leaving them out made the uncertainty 2-3x too big (checked against a full-chain Monte Carlo)
    # areas: [power, peak], undetected points NaN; area_cov: [peak, power, power] (see peak_uncertainties)
    # returns the centre powers (mW), alpha and its uncertainty [window, peak]
    log_p = np.log(np.asarray(powers_mw, dtype=float))
    n_pow, n = areas.shape
    n_win = max(n_pow - window + 1, 0) # Number of runs (0 if there are fewer powers than window)

    centres = np.zeros(n_win)
    alpha = np.full((n_win, n), np.nan)
    alpha_errs = np.full((n_win, n), np.nan)
    for s in range(0, n_win):
        p = log_p[s:s + window]
        centres[s] = np.exp(np.mean(p))
        slope_w = (p - p.mean()) / np.sum((p - p.mean())**2) # Weight of each ln J in the slope

        for j in range(0, n):
            a = areas[s:s + window, j]
            if np.all(np.isfinite(a)):
                alpha[s, j] = np.polyfit(p, np.log(a), 1)[0]
                c = area_cov[j, s:s + window, s:s + window] / np.outer(a, a) # Covariance of the run's ln J values
                alpha_errs[s, j] = np.sqrt(slope_w @ c @ slope_w)

    return centres, alpha, alpha_errs
