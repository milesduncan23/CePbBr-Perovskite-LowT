from pathlib import Path

# ==========================================
# Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "CSV_Data"
OUTPUT_DIR = BASE_DIR / "Output"
SPECTRA_DIR = OUTPUT_DIR / "Spectra" # One deconvolution plot per power, per sample (left out of git, see .gitignore)
PEAKS_DIR = OUTPUT_DIR / "Peaks"     # Intensity, exponent and centre vs power plots, per sample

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

# Peak positions relative to B2 (the line that dominates at low power), measured from the 320 mW spectra of all
# five samples (every sample agrees within ~2 meV). Names follow the peak families of the group's RT paper
# (J. Mater. Chem. C, d6tc00159a, SI Fig. S7), whose A1-A4, B1, B2 and C1 energies line up with these at 55 K.
# C3 (+20.4) was dropped: it sat on top of C1 in the 10% and 20% fits, and leaving it out costs at most 0.003% RMS
#                A1     A2     A3     A4    B1a    B1b    B'    B2    C1
PEAK_OFFSETS = (-69.3, -58.2, -47.7, -41.1, -29.4, -23.2, -12.4, 0.0, 12.3) # meV
REF_POS = 2.309 # eV, B2 position at 320 mW (each sample's first fit slides the whole template up to TEMPLATE_SEARCH to line up)
N_PEAKS = len(PEAK_OFFSETS)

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
TEMPLATE_SEARCH = 0.006 # eV, how far the whole template may slide to line up with the data, under half the ~10 meV A-peak spacing.
                        # This also takes up the energy calibration difference between measurement sessions
                        # (slides used: undoped +2.8, 10% +2.0, 20% -2.4, 30% -0.6, 40% -0.4 meV)
TEMPLATE_TOL = 0.006    # eV, how far a center may stray from its template position. Wider than FIRST_FIT_SHIFT, so it never counts now
FIRST_FIT_SHIFT = 0.004 # eV, how far a center may move from its template position

# Every lower power (fitting.fit_locked) and the joint fit (fitting.fit_joint)
MAX_SHIFT = 0.005 # eV, how far a peak may move from its highest-power position, half the ~10 meV peak spacing.
                  # Tested at 8 meV (while C3 was still in the template): no better fit, and C1 and C3 merged onto the same energy in two samples
MAX_MOVE = 0.003  # eV, how far the joint fit may move a peak's highest-power position away from the first fit

# Every fit
MIN_GAP = 0.004               # eV, neighbouring centers never get closer than this, at any power. The joint fit holds it with a penalty
                              # instead of a hard limit and prints every pair it holds there: those two may really be one line split in two
SIGMA_BOUNDS = (0.002, 0.012) # eV. The widest lines (B1b, B', C1 near 320 mW) need up to ~10 meV
ETA_BOUNDS = (0.0, 1.0)       # Fully Gaussian (0) to fully Lorentzian (1)

# ==========================================
# Fitting
# ==========================================

# After the one-at-a-time fits (highest power first), refit all powers of a sample together: shared peak pattern,
# and line widths that may only change smoothly with power (see fitting.fit_joint)
JOINT_FIT = True

# How much the curvature (smoothed 2nd derivative) of each spectrum counts in the joint fit, next to the spectrum
# itself. 0 = off. Meant to make the fit care about small dips and sharp tops, but tested at 1 and 3 it never
# reproduced the A3/A4 dip and made the rest of the fit slightly worse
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