import numpy as np

import config as cfg
from fitting import load_sample, noise_level, fit_free, fit_locked, fit_joint, peak_area, local_exponent
from plotting import plot_spectrum, plot_peakIntensity_powers, plot_peakExponents_powers, plot_peakCentres_powers, plot_combinedIntensity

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

for i in cfg.SAMPLES:
    print(f"Fitting {cfg.DOPE_LABELS[i]}") # Any parameter fit_joint finds on its limit is printed below this

    # Read and process data
    x_data, spectra = load_sample(cfg.DATA_DIR / (cfg.FILES[i] + ".xlsx"))

    power_names = list(spectra) # Low -> high, as in the spreadsheet
    powers_mw = [float(power.split()[0]) for power in power_names]

    fits = [None] * len(power_names)
    offsets = [None] * len(power_names)
    slopes = [None] * len(power_names) # Background slope of each power, goes with its offset (see fitting.background)

    # Fit from the highest power down: the brightest spectrum gives the most reliable first fit, and its peak
    # positions (the pattern) are where every lower power starts; each peak may then move on its own, up to MAX_SHIFT (config)
    pattern = None
    prev = None
    prev_slope = None

    for k in range(len(power_names) - 1, -1, -1):
        y_data = spectra[power_names[k]]

        if pattern is None:
            peaks, offset, slope = fit_free(x_data, y_data, cfg.N_PEAKS, cfg.PEAK_OFFSETS, cfg.REF_POS)
            pattern = peaks
        else:
            peaks, offset, slope = fit_locked(x_data, y_data, pattern, prev, prev_slope)
        prev = peaks
        prev_slope = slope

        # Store at index k, so results stay in low -> high power order
        fits[k] = peaks
        offsets[k] = offset
        slopes[k] = slope

    fits = np.array(fits) # [power, peak, parameter], parameters: amp, center, sigma, eta

    # Refit every power together, starting from the fits above (see fit_joint)
    if cfg.JOINT_FIT:
        fits, offsets, slopes = fit_joint(x_data, list(spectra.values()), powers_mw, fits, offsets, slopes, cfg.CURVATURE_WEIGHT)

    # Noise level of each spectrum, for the detection limit below
    noise = []
    for k in range(0, len(power_names)):
        noise.append(noise_level(spectra[power_names[k]]))

    results[i] = {
        "energy": x_data,
        "spectra": list(spectra.values()), # One y array per power
        "power_names": power_names,        # e.g. "10 mW", used in titles and file names
        "powers": powers_mw,               # mW
        "peaks": fits,
        "offsets": offsets,
        "slopes": slopes,                  # Background slope per power, intensity per eV (see fitting.background)
        "noise": noise,                    # One noise level per power, same units as the spectra
        "areas": peak_area(fits[:, :, 0], fits[:, :, 2], fits[:, :, 3]), # Integrated intensity J [power, peak], a new array,
                                                                         # so leaving out undetected / garbage points never touches the fits
        "fwhm": 2.355 * fits[:, :, 2],     # Math might differ, this is the equation for Gaussians
    }

# Leave out areas below the detection limit (intensity plots only): a peak whose amplitude is smaller than
# DETECTION_SNR noise units is not really measured, and its near-zero area would spike down on the log axes
for i in results:
    for k in range(0, len(results[i]["powers"])):
        limit = cfg.DETECTION_SNR * results[i]["noise"][k]
        for j in range(0, cfg.N_PEAKS):
            if results[i]["peaks"][k, j, 0] < limit:
                results[i]["areas"][k, j] = np.nan

# Leave out points flagged as garbage in config (intensity plots only)
for (i, p, j) in cfg.GARBAGE_PEAKS:
    if i in results:
        results[i]["areas"][p, j] = np.nan

# Local power-law exponent of every peak (see fitting.local_exponent), from the detected areas only,
# so it has to come after the two loops above
for i in results:
    centres, alpha = local_exponent(results[i]["powers"], results[i]["areas"], cfg.EXPONENT_WINDOW)
    results[i]["exp_powers"] = centres # Centre power of each window (mW)
    results[i]["alpha"] = alpha        # [window, peak]

# ==========================================
# Per-Sample Plotting
# ==========================================

for i in results:
    sample = results[i]
    label = cfg.DOPE_LABELS[i]

    # One deconvolution plot per power
    for k in range(0, len(sample["powers"])):
        plot_spectrum(sample["energy"], sample["spectra"][k], sample["peaks"][k], sample["offsets"][k], sample["slopes"][k],
                      label, sample["power_names"][k])

    # Integrated intensity J, its local power-law exponent & centre vs power
    plot_peakIntensity_powers(sample["powers"], sample["areas"], label)
    plot_peakExponents_powers(sample["exp_powers"], sample["alpha"], label)
    plot_peakCentres_powers(sample["powers"], sample["peaks"][:, :, 1], label)

# ==========================================
# Combined Figures
# ==========================================

#plot_combinedIntensity(results, (0, 4), cfg.LI_LABELS, "undoped_40%_peaks.png")
#plot_combinedIntensity(results, (1, 2, 3), cfg.LI_LABELS, "10_20_30%_peaks.png")