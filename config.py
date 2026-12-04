from pathlib import Path

# ==========================================
# Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "CSV_Data"
OUTPUT_DIR = BASE_DIR / "Output"
SPECTRA_DIR = OUTPUT_DIR / "Spectra"
PEAKS_DIR = OUTPUT_DIR / "Peaks" # Plots relating to trends for individual peaks
EXTRA_DIR = OUTPUT_DIR / "Extra" # Diagnostic plots of the fit itself (residual heatmap)

# ==========================================
# Samples
# ==========================================

FILES = ["ES073(undoped) @55K Fluence dependece",
         "ES074(10_ doped) @55K Fluence dependece",
         "ES075(20_ doped) @55K Fluence dependece",
         "ES076(30_ doped) @55K Fluence dependece",
         "ES077(40_ doped) @55K Fluence dependece"]

DOPE_LABELS = ["Undoped", "10% Doped", "20% Doped", "30% Doped", "40% Doped"] # Titles and output folder names
LI_LABELS = ["0% Li", "10% Li", "20% Li", "30% Li", "40% Li"]                 # Panel labels in the combined figures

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
REF_POS = 2.309 # eV, G2 position at 320 mW (each sample's first fit slides the whole template up to TEMPLATE_SEARCH to line up).
                # Keep it at 2.309: from 2.307 the slide can reach a match one peak spacing too low in the 10% sample
N_PEAKS = len(PEAK_OFFSETS)

# Legend name and plot colour of each peak, in the same order as PEAK_OFFSETS, so a peak looks the same in every plot
# (see plotting.peak_styles). A peak past the end of PEAK_NAMES (or set to None) is called "Peak j"; a peak past the end
# of PEAK_COLORS (or set to None) gets a random colour, the same one in every plot and every run.
# Colours: any matplotlib name ("tab:blue", "navy") or hex code ("#1f77b4"). Giving a family one shade helps judge groupings
# Each family has one hue, light to dark within it: E blue, F orange, G green, H magenta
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
# Tested on each sample's 320 mW spectrum alone (background held >= 0), E1-E4 + H1 asymmetric fit 10-32% better (chi2)
# than all pseudo-Voigts and took away the misfit below E1, where the pseudo-Voigts' Lorentzian tails needed a negative background
ASYMMETRIC_PEAKS = ("E1", "E2", "H1") # Peak H1 seems to sometimes benefit from an asymmetric peak. E1 and E2 definitely benefit.
TAIL_BOUNDS = (0.0015, 0.030) # eV, decay length of the tail. Not much lower: a short tail starts so many sigma out that it stops
                              # changing the line at all, and the fits can't settle (at 0.3 meV a 40% fit never converged).
                              # At 1.5 meV and sigma ~3 meV the tail starts ~2 sigma out, close to a plain Gaussian
TAIL_START = 0.008            # eV, where the first fit starts every tail (a long start found the best fit in the tests)

# ==========================================
# Uncertainties
# ==========================================

# How the uncertainty bars (areas, centres, exponents) are estimated, inside fitting.fit_joint:
#   "linearized"  - from the jacobian J of the joint fit at its solution (how every residual changes with every
#                   parameter): C = (J^T J)^-1, i.e. how sharply the cost rises around that one solution. Takes seconds.
#                   Treats the fit as linear there, so it is too small where peaks can trade area between equally
#                   good fits (40% F/G region, 2-8x in the Monte Carlo test)
#   "monte-carlo" - refits MC_COPIES synthetic copies of each sample (the fit + fresh noise of the measured size) through
#                   the whole fit chain, template slide included, and takes the spread (fitting.monte_carlo_covariance).
#                   Slow: ~5-8 min per sample at 50 copies on 24 cores, ~25-30 min for all five
# A missing or unknown value prints a warning and falls back to "linearized".
# Both only count the noise in the spectra: neither covers what the model gets wrong (line shape, background)
# Without the joint fit (JOINT_FIT = False) the uncertainties are always "linearized", one spectrum at a time
UNCERTAINTY = "linearized"
MC_COPIES = 50   # Synthetic copies per sample. The bars themselves are good to about 1 / sqrt(2 * MC_COPIES) (10% at 50)
MC_SEED = 0      # Same seed = same copies = same bars every run
MC_WORKERS = None # CPU Threads used in MC (one per core). None = every core but two

# Fit assessment (a diagnostic, for now and then): runs BOTH uncertainty methods, whatever UNCERTAINTY says (so the Monte
# Carlo runs every time, ~30 min), and plots Monte Carlo / linearized for every bar in Output/Extra: one
# uncertainty_comp_<quantity>.png per quantity in UNCERTAINTY_COMP, and fit_assessment.png with the residual heatmap
# beside the area comparison. The plotted bars still come from UNCERTAINTY. residual_heatmap.png is made either way
FIT_ASSESSMENT = False
UNCERTAINTY_COMP = ("area",) # Bars to compare: any of "area" (J), "alpha" (local exponent), "centre"
# Since UNCERTAINTY_COMP is a tuple, our first argument {}"area",} must be followed by a comma as shown.

# ==========================================
# Fitting
# ==========================================

# After the one-at-a-time fits (highest power first), refit all powers of a sample together: shared peak pattern,
# and line widths that may only change smoothly with power (see fitting.fit_joint)
JOINT_FIT = True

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

# Neighbouring powers in each local power-law exponent fit (peaks_exponent.png, see fitting.local_exponent).
# 3 keeps the ends of the power range; 5 is smoother but loses about two powers at each end
EXPONENT_WINDOW = 3