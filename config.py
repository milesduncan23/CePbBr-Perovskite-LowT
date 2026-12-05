from pathlib import Path

# ==========================================
# Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "CSV_Data"
OUTPUT_DIR = BASE_DIR / "Output"
SPECTRA_DIR = OUTPUT_DIR / "Spectra"
PEAKS_DIR = OUTPUT_DIR / "Peaks"
EXTRA_DIR = OUTPUT_DIR / "Extra"

# ==========================================
# Samples
# ==========================================

FILES = ["ES073(undoped) @55K Fluence dependece",
         "ES074(10_ doped) @55K Fluence dependece",
         "ES075(20_ doped) @55K Fluence dependece",
         "ES076(30_ doped) @55K Fluence dependece",
         "ES077(40_ doped) @55K Fluence dependece"]

DOPE_LABELS = ["Undoped", "10% Doped", "20% Doped", "30% Doped", "40% Doped"]
LI_LABELS = ["0% Li", "10% Li", "20% Li", "30% Li", "40% Li"]

SAMPLES = range(0, 5) # Which samples to run (index into FILES)

# ==========================================
# Peak Template
# ==========================================

# Peak positions relative to G2 (the line that dominates at low power), measured from the 320 mW spectra of all
# five samples (every sample agrees within ~2 meV). Four families by energy: E (low energy), F (intermediate),
# G (principal emission) and H (high-energy tail). The old names under each follow the peak families of the group's
# RT paper (J. Mater. Chem. C, d6tc00159a, SI Fig. S7), whose A1-A4, B1, B2 and C1 energies line up with these at 55 K.
# C3 (+20.4) was dropped: it sat on top of C1 (now H1) in the 10% and 20% fits, and leaving it out costs at most 0.003% RMS
#                E1     E2     E3     E4     F1     F2    G1    G2    H1
#                A1     A2     A3     A4    B1a    B1b    B'    B2    C1   (old names)
PEAK_OFFSETS = (-69.3, -58.2, -47.7, -41.1, -29.4, -23.2, -12.4, 0.0, 12.3) # meV
REF_POS = 2.309 # eV, G2 position at 320 mW
N_PEAKS = len(PEAK_OFFSETS)

PEAK_NAMES = ("E1", "E2", "E3", "E4", "F1", "F2", "G1", "G2", "H1")
PEAK_COLORS = ("#39cdcd", "#2d9dc1", "#396eed", "#483da5", # E1-E4
               "#f0a432", "#b64e10",                       # F1-F2
               "#6cc658", "#0b764d",                       # G1-G2
               "#d446a1")                                  # H1

# Detection limit: a fitted amplitude below this many noise units of its spectrum counts as not detected
# and is left out of the integrated intensity (J) plots and slope fits (the fits themselves are kept as they are)
DETECTION_SNR = 3

# Extra points to leave out of the integrated intensity (J) plots by hand: (sample, power index, peak index), all counted from 0
# The old (0, 0, 1) entry (Undoped, 10 mW, peak 2) is now caught by the detection limit
GARBAGE_PEAKS = []

# ==========================================
# Peak Bounds
# ==========================================

# Limits on the fitted peaks, read by the fits in fitting.py. The joint fit prints every parameter that ends up on one
# of these ("Limit: ..."): then either the limit or the fit logic is wrong

# First fit (highest power, fitting.auto_guesses). Each center may move from its template position by the smallest of
# FIRST_FIT_SHIFT, TEMPLATE_TOL, and how far it can go before coming within MIN_GAP of a neighbour
TEMPLATE_SEARCH = 0.006 # eV, how far the whole template may slide to line up with the data, under half the ~10 meV E-peak spacing.
                        # This also takes up the energy calibration difference between measurement sessions
                        # (slides used: undoped +2.8, 10% +2.0, 20% -2.4, 30% -0.6, 40% -0.4 meV)
TEMPLATE_TOL = 0.006    # eV, how far a center may stray from its template position. Wider than FIRST_FIT_SHIFT, so it never counts now
FIRST_FIT_SHIFT = 0.004 # eV, how far a center may move from its template position

# Every lower power (fitting.fit_locked) and the joint fit (fitting.fit_joint)
MAX_SHIFT = 0.005 # eV, how far a peak may move from its highest-power position, half the ~10 meV peak spacing.
                  # Tested at 8 meV (while C3 was still in the template): no better fit, and H1 and C3 merged onto the same energy in two samples
MAX_MOVE = 0.003  # eV, how far the joint fit may move a peak's highest-power position away from the first fit

# Every fit
MIN_GAP = 0.004               # eV, min peak seperation, meant to preserve our assumed peak structure
                              # instead of a hard limit and prints every pair it holds there: those two may really be one line split in two
SIGMA_BOUNDS = (0.002, 0.012) # eV. The widest lines (F2, G1, H1 near 320 mW) need up to ~10 meV
ETA_BOUNDS = (0.0, 1.0)       # Fully Gaussian (0) to fully Lorentzian (1)

# ==========================================
# Line Shape
# ==========================================

# Peaks fitted with an asymmetric line instead of the symmetric pseudo-Voigt: a Gaussian whose high-energy side turns
# into an exponential tail (see fitting.gauss_exp). By name, as in PEAK_NAMES, e.g. ("E1", "E2", "E3", "E4", "H1").
# () = every peak a pseudo-Voigt. For these peaks the 4th fit parameter is the tail's decay length (eV) in place of eta;
# amp is still the height and center the maximum.
# A name with a sample after "_" holds for that sample only: "H1_40%" = H1 asymmetric in the 40% sample, a pseudo-Voigt in
# the rest. The sample is the first word of its DOPE_LABELS or LI_LABELS entry, so "H1_40%", "H1_0%" and "H1_Undoped" all work.
# Full chain on top of E1, E2 (2026-12-03): H1 asymmetric changes chi2 by -0.5 / +3.0 / +2.7 / 0.0 / -6.3% (undoped .. 40%),
# so it only helps 40%
# Tested on each sample's 320 mW spectrum alone (background held >= 0), E1-E4 + H1 asymmetric fit 10-32% better (chi2)
# than all pseudo-Voigts and took away the misfit below E1, where the pseudo-Voigts' Lorentzian tails needed a negative background
ASYMMETRIC_PEAKS = ("E1", "E2", "H1_40%") # Peak H1 seems to sometimes benefit from an asymmetric peak. E1 and E2 definitely benefit.
TAIL_BOUNDS = (0.0015, 0.030) # eV, decay length of the tail. Not much lower: a short tail starts so many sigma out that it stops
                              # changing the line at all, and the fits can't settle (at 0.3 meV a 40% fit never converged).
                              # At 1.5 meV and sigma ~3 meV the tail starts ~2 sigma out, close to a plain Gaussian
TAIL_START = 0.008            # eV, where the first fit starts every tail (a long start found the best fit in the tests)

# ==========================================
# Uncertainties
# ==========================================

# How the uncertainty bars (areas, centres, exponents) are estimated, in uncertainty.py (apart from the fits in fitting.py):
#   "linearized"  - from the jacobian J of the joint fit at its solution (how every residual changes with every
#                   parameter): C = (J^T J)^-1, i.e. how sharply the cost rises around that one solution. Takes seconds.
#                   Treats the fit as linear there, so it is too small where peaks can trade area between equally
#                   good fits (40% F/G region, 2-8x in the Monte Carlo test). An eta on either end of ETA_BOUNDS is
#                   held fixed, as in the fits (see uncertainty.eta_on_limit)
#   "monte-carlo" - refits MC_COPIES synthetic copies of each sample (the fit + fresh noise of the measured size) through
#                   the whole fit chain, template slide included, and takes the spread (uncertainty.monte_carlo_covariance).
#                   Slow: ~5-8 min per sample at 50 copies on 24 cores, ~25-30 min for all five
# A missing or unknown value prints a warning and falls back to "linearized".
# Both only count the noise in the spectra: neither covers what the model gets wrong (line shape, background)
# Without the joint fit (JOINT_FIT = False) "linearized" works one spectrum at a time, and the Monte Carlo copies skip the
# joint fit too
UNCERTAINTY = "monte-carlo"
MC_COPIES = 100   # Synthetic copies per sample
MC_SEED = 61      # Resample generation seed, combined with the sample so every sample gets its own noise
MC_WORKERS = None # CPU Threads used in MC. Defaults to None, corresponding to all but two logical threads

# Fit assessment (a diagnostic, for now and then): runs BOTH uncertainty methods, whatever UNCERTAINTY says (so the Monte
# Carlo runs every time, ~30 min), for the Monte Carlo / linearized comparison of every bar in the plots below
# (PLOT_UNCERTAINTY_COMP, PLOT_FIT_ASSESSMENT). The plotted bars still come from UNCERTAINTY
FIT_ASSESSMENT = True
UNCERTAINTY_COMP = ("area", "alpha") # Bars to compare: any of "area" (J), "alpha" (local exponent), "centre", one column each, left to right in this order
# Since UNCERTAINTY_COMP is a tuple, our first argument must have a comma like ("area",)

# Plots in Output/Extra. The uncertainty comparison and the fit assessment need FIT_ASSESSMENT = True
PLOT_UNCERTAINTY_COMP = True                              # Monte Carlo / linearized ratio, one column per quantity in UNCERTAINTY_COMP
UNCERTAINTY_COMP_NAME = "model_comparison.png"

PLOT_FIT_ASSESSMENT = True                                # The residual heatmap with the same columns to its right
FIT_ASSESSMENT_NAME = "fit_assessment.png"

PLOT_RESIDUAL_HEATMAP = True                              # Noise-normalised fit residual of every sample, FIT_ASSESSMENT or not
RESIDUAL_HEATMAP_NAME = "residual_heatmap.png"

# ==========================================
# Fitting
# ==========================================

# After the one-at-a-time fits (highest power first), refit all powers of a sample together: shared peak pattern,
# and line widths that may only change smoothly with power (see fitting.fit_joint)
JOINT_FIT = True

# How much each point counts in the joint fit (fitting.fit_joint): its misfit is divided by the noise there.
#   "spectrum" - one noise level per spectrum (its dark noise, see fitting.noise_level), the same at every point
#   "point"    - the noise at each point, which grows under the bright peaks (shot noise: up to ~4x the dark noise at the
#                peak tops), measured from the one-at-a-time fits (fitting.point_noise) and held fixed in the joint fit
# With "spectrum" the peak tops count up to ~20x too much next to the wings, tails and valleys, which is where the line
# shapes, the background and overlapping peaks get decided. Missing = "spectrum"; no effect with JOINT_FIT = False
# Tested (full chain, 2026-12-03), "point" against "spectrum": chi2 at the real noise -2.4 / -7.6 / -3.7 / -0.5 / -5.8%
# (undoped .. 40%), mostly below E1 and above G2. Monte Carlo J bars 0.61x (10%) and 0.65x (40%), i.e. a more precise fit,
# but the linearized bars hardly change, so they now come out ~1.6-1.8x bigger than the Monte Carlo ones. Areas of
# overlapping lines move (40% F1 +234%, F2 -86%; undoped E2 +64%, H1 -41%), E1 within ~10%
NOISE_WEIGHTS = "point"
# Setting this to "spectrum" also turns on misfit_scale (uncertainty.joint_covariance): the linearized uncertainties of each spectrum
# grow by its leftover misfit, to make up for the shot noise the "spectrum" weights leave out. Off with "point"

# How much the curvature (smoothed 2nd derivative) of each spectrum counts in the joint fit, next to the spectrum
# itself. 0 = off. Meant to make the fit care about small dips and sharp tops, but tested at 1 and 3 it never
# reproduced the E3/E4 dip and made the rest of the fit slightly worse
CURVATURE_WEIGHT = 0

# ==========================================
# Plot Settings
# ==========================================

ENERGY_RANGE = (2.23, 2.35) # eV, zoom on the active region in the spectrum plots
FIG_SIZE = (12, 7)          # Single-panel figures
DPI = 300

# Colour scale of the heatmaps in Output/Extra (residual heatmap, uncertainty comparison, fit assessment)
HEATMAP_CMAP = "RdBu_r" # Any matplotlib colour map. A diverging one (white in the middle) shows which way each cell is off
RESIDUAL_CLIP = 4       # Noise units, the residual colour saturates beyond +/- RESIDUAL_CLIP
RATIO_CLIP = 4          # Monte Carlo / linearized ratio colour runs from 1 / RATIO_CLIP to RATIO_CLIP, saturates beyond.
                        # Keep it a power of 2 (2, 4, 8): the colour bar ticks double up from 1 / RATIO_CLIP

# Neighbouring powers in each local power-law exponent fit (peaks_exponent.png, see fitting.local_exponent).
# 3 keeps the ends of the power range; 5 is smoother but loses about two powers at each end
EXPONENT_WINDOW = 3