import numpy as np

import config as cfg
from fitting import load_sample, noise_level, point_noise, fit_each_power, fit_joint, peak_area, peak_uncertainties, spectrum_covariance, local_exponent, peak_profile, background, uncertainty_method, use_sample
from plotting import plot_spectrum, plot_peakIntensity_powers, plot_peakExponents_powers, plot_peakCentres_powers, plot_comp_peakIntensity, plot_residualHeatmap, plot_uncertaintyComparison, plot_fitAssessment

# ==========================================
# TO-DO
# ==========================================

# Add subplot like fig 6

# Create a single fit parameter per sample, where we can vary the amplitude of the
# distributions only between powers to obtain a more consistent fit

# Investigate misfits due to limits on peak variation from guess positions

# Fit uncertainties

# ==========================================
# Fitting
# ==========================================

results = {}

# Uncertainty method of the bars (UNCERTAINTY in config, "linearized" if it is missing or unknown); FIT_ASSESSMENT runs
# both methods, to compare them (see Fit Assessment below)
uncertainty = uncertainty_method(getattr(cfg, "UNCERTAINTY", None))
methods = [uncertainty]
if cfg.FIT_ASSESSMENT:
    methods = ["linearized", "monte-carlo"]

for i in cfg.SAMPLES:
    print(f"Fitting {cfg.DOPE_LABELS[i]}") # Any parameter fit_joint finds on its limit is printed below this
    use_sample(i) # Which sample this is, for entries like "H1_40%" in ASYMMETRIC_PEAKS (config) and the Monte Carlo noise

    # Read and process data
    x_data, spectra = load_sample(cfg.DATA_DIR / (cfg.FILES[i] + ".xlsx"))

    power_names = list(spectra) # Low -> high, as in the spreadsheet
    powers_mw = [float(power.split()[0]) for power in power_names]

    # Fit every power on its own, from the highest power down (see fitting.fit_each_power): the brightest spectrum gives
    # the most reliable first fit, and its peak positions (the pattern) are where every lower power starts; each peak
    # may then move on its own, up to MAX_SHIFT (config)
    # fits: [power, peak, parameter], parameters: amp, center, sigma, eta (tail for ASYMMETRIC_PEAKS, see config);
    # offsets and slopes: the background of each power (see fitting.background)
    fits, offsets, slopes = fit_each_power(x_data, list(spectra.values()))

    # Refit every power together, starting from the fits above (see fit_joint); also gives the covariance of every
    # peak's parameters for the uncertainties below, by each method in methods: {method: covariance}
    if cfg.JOINT_FIT:
        fits, offsets, slopes, peak_covs = fit_joint(x_data, list(spectra.values()), powers_mw, fits, offsets, slopes, cfg.CURVATURE_WEIGHT,
                                                     methods)

    # Noise level of each spectrum, for the detection limit below
    noise = []
    for k in range(0, len(power_names)):
        noise.append(noise_level(spectra[power_names[k]]))

    # Without the joint fit every spectrum was fit on its own, so its covariance comes from that spectrum alone. The
    # Monte Carlo runs inside fit_joint, so without it the bars are always linearized and there is nothing to compare
    if not cfg.JOINT_FIT:
        if uncertainty == "monte-carlo" or cfg.FIT_ASSESSMENT:
            print("    JOINT_FIT is off: linearized uncertainties only, no Monte Carlo or fit assessment (see config)")
        peak_covs = {"linearized": spectrum_covariance(x_data, fits, noise)}

    # Uncertainty of every peak's area and centre by every method that was run, and how each peak's area errors at
    # different powers move together, for the exponent's uncertainty (see fitting.peak_uncertainties)
    errs = {}
    for name in peak_covs:
        area_errs, centre_errs, area_cov = peak_uncertainties(fits, peak_covs[name])
        errs[name] = {"area_errs": area_errs, "centre_errs": centre_errs, "area_cov": area_cov}

    # The uncertainty bars: by the method in UNCERTAINTY (linearized without the joint fit)
    bars = uncertainty
    if bars not in errs:
        bars = "linearized"
    area_errs = errs[bars]["area_errs"].copy() # Copies, so leaving out undetected points below doesn't touch errs
    centre_errs = errs[bars]["centre_errs"].copy()
    area_cov = errs[bars]["area_cov"]

    # Noise-normalised residual of every point, (measured - fit) / noise at that point (see fitting.point_noise),
    # for the residual heatmap
    residuals = []
    for k in range(0, len(power_names)):
        y_data = spectra[power_names[k]]
        signal = np.zeros_like(x_data)
        for j in range(0, cfg.N_PEAKS):
            signal += peak_profile(x_data, fits[k, j], j)
        y_fit = background(x_data, offsets[k], slopes[k]) + signal
        residuals.append((y_data - y_fit) / point_noise(y_data, y_fit, signal))

    results[i] = {
        "energy": x_data,
        "spectra": list(spectra.values()), # One y array per power
        "power_names": power_names,        # e.g. "10 mW", used in titles and file names
        "powers": powers_mw,               # mW
        "peaks": fits,
        "offsets": offsets,
        "slopes": slopes,                  # Background slope per power, intensity per eV (see fitting.background)
        "noise": noise,                    # One noise level per power, same units as the spectra
        "areas": peak_area(fits),          # Integrated intensity J [power, peak], a new array,
                                           # so leaving out undetected / garbage points never touches the fits
        "area_errs": area_errs,            # Uncertainty of each area [power, peak]
        "area_cov": area_cov,              # Covariance of each peak's areas between powers [peak, power, power], diagonal = area_errs^2.
                                           # Not cut below the detection limit: local_exponent skips undetected points itself
        "centre_errs": centre_errs,        # Uncertainty of each centre (eV) [power, peak]
        "fwhm": 2.355 * fits[:, :, 2],     # Math might differ, this is the equation for Gaussians (not right for ASYMMETRIC_PEAKS)
        "residuals": np.array(residuals),  # (measured - fit) / noise at every point [power, point]
        "errs": errs,                      # Every method's uncertainties, {method: {"area_errs", "centre_errs", "area_cov"}},
                                           # for the fit assessment (both methods only with FIT_ASSESSMENT)
    }

# Leave out areas below the detection limit (intensity plots only): a peak whose amplitude is smaller than
# DETECTION_SNR noise units is not really measured, and its near-zero area would spike down on the log axes.
# The centre plot keeps these points, but without uncertainty bars: nothing measures their centre
for i in results:
    for k in range(0, len(results[i]["powers"])):
        limit = cfg.DETECTION_SNR * results[i]["noise"][k]
        for j in range(0, cfg.N_PEAKS):
            if results[i]["peaks"][k, j, 0] < limit:
                results[i]["areas"][k, j] = np.nan
                results[i]["area_errs"][k, j] = np.nan
                results[i]["centre_errs"][k, j] = np.nan

# Leave out points flagged as garbage in config (intensity plots only)
for (i, p, j) in cfg.GARBAGE_PEAKS:
    if i in results:
        results[i]["areas"][p, j] = np.nan
        results[i]["area_errs"][p, j] = np.nan

# Local power-law exponent of every peak and its uncertainty (see fitting.local_exponent), from the detected areas only,
# so it has to come after the two loops above
for i in results:
    centres, alpha, alpha_errs = local_exponent(results[i]["powers"], results[i]["areas"], results[i]["area_cov"], cfg.EXPONENT_WINDOW)
    results[i]["exp_powers"] = centres    # Centre power of each window (mW)
    results[i]["alpha"] = alpha           # [window, peak]
    results[i]["alpha_errs"] = alpha_errs # [window, peak]

# ==========================================
# Fit Assessment
# ==========================================

# Monte Carlo / linearized ratio of every uncertainty bar (FIT_ASSESSMENT in config), for the comparison plots: above 1
# the linearized bar is too small. NaN wherever no bar is plotted (undetected and garbage points, as above).
# Only for samples where both methods were run
for i in results:
    errs = results[i]["errs"]
    if "linearized" not in errs or "monte-carlo" not in errs:
        continue
    lin = errs["linearized"]
    mc = errs["monte-carlo"]

    ratio_area = mc["area_errs"] / lin["area_errs"]
    ratio_centre = mc["centre_errs"] / lin["centre_errs"]
    ratio_area[np.isnan(results[i]["areas"])] = np.nan
    ratio_centre[np.isnan(results[i]["centre_errs"])] = np.nan

    # Exponent uncertainty by each method, from the same detected areas as above
    alpha_lin = local_exponent(results[i]["powers"], results[i]["areas"], lin["area_cov"], cfg.EXPONENT_WINDOW)[2]
    alpha_mc = local_exponent(results[i]["powers"], results[i]["areas"], mc["area_cov"], cfg.EXPONENT_WINDOW)[2]

    results[i]["uncertainty_ratio"] = {"area": ratio_area,           # [power, peak]
                                       "centre": ratio_centre,       # [power, peak]
                                       "alpha": alpha_mc / alpha_lin} # [window, peak]

# ==========================================
# Per-Sample Plotting
# ==========================================

for i in results:
    use_sample(i) # Line shapes of this sample in the spectrum plots (entries like "H1_40%" in ASYMMETRIC_PEAKS)
    sample = results[i]
    label = cfg.DOPE_LABELS[i]

    # One deconvolution plot per power
    for k in range(0, len(sample["powers"])):
        plot_spectrum(sample["energy"], sample["spectra"][k], sample["peaks"][k], sample["offsets"][k], sample["slopes"][k],
                      label, sample["power_names"][k])

    # Integrated intensity J, its local power-law exponent & centre vs power
    plot_peakIntensity_powers(sample["powers"], sample["areas"], sample["area_errs"], label)
    plot_peakExponents_powers(sample["exp_powers"], sample["alpha"], sample["alpha_errs"], label)
    plot_peakCentres_powers(sample["powers"], sample["peaks"][:, :, 1], sample["centre_errs"], label)

# ==========================================
# Combined Figures
# ==========================================

#plot_comp_peakIntensity(results, (0, 4), cfg.LI_LABELS, "undoped_40%_peaks.png")
#plot_comp_peakIntensity(results, (1, 2, 3), cfg.LI_LABELS, "10_20_30%_peaks.png")

# ==========================================
# Fit Diagnostics
# ==========================================

# Residual heatmap (PLOT_RESIDUAL_HEATMAP in config) of every sample that was run, one panel each
if cfg.PLOT_RESIDUAL_HEATMAP:
    plot_residualHeatmap(results, tuple(results), cfg.DOPE_LABELS, cfg.RESIDUAL_HEATMAP_NAME)

# Uncertainty comparison (PLOT_UNCERTAINTY_COMP in config, needs FIT_ASSESSMENT): one column per quantity in
# UNCERTAINTY_COMP, left to right in that order
if cfg.PLOT_UNCERTAINTY_COMP:
    plot_uncertaintyComparison(results, tuple(results), cfg.DOPE_LABELS, cfg.UNCERTAINTY_COMP, cfg.UNCERTAINTY_COMP_NAME)

# Fit assessment (PLOT_FIT_ASSESSMENT in config, needs FIT_ASSESSMENT): the residual heatmap with the same columns to its right
if cfg.PLOT_FIT_ASSESSMENT:
    panels = ["residual"] # Residual heatmap on the left, then every quantity in UNCERTAINTY_COMP
    for quantity in cfg.UNCERTAINTY_COMP:
        panels.append(quantity)
    plot_fitAssessment(results, tuple(results), cfg.DOPE_LABELS, panels, cfg.FIT_ASSESSMENT_NAME)