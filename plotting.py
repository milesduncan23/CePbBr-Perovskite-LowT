import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb, LogNorm

import config as cfg
from fitting import peak_profile, background

# ==========================================
# Helpers
# ==========================================

def peak_styles(n):
    # Colour and legend name of each of n peaks, so a peak looks the same in every plot. Both come from config
    # (PEAK_COLORS, PEAK_NAMES, in template order). A peak with no colour there (past the end of the list, or None) gets a
    # random one, drawn with a fixed seed so it is the same in every plot and every run. A peak with no name is "Peak j"

    # ==========================================
    # Settings
    # ==========================================

    seed = 1                 # Change to draw a different set of random colours
    saturation = (0.5, 0.9)  # Random colours stay away from grey ...
    brightness = (0.45, 0.8) # ... and from white, so they stand out on the white background

    rng = np.random.default_rng(seed)
    colors = []
    names = []
    for j in range(0, n):
        # Every peak draws its random colour, used or not, so it never depends on which colours are set in config
        random_color = hsv_to_rgb([rng.uniform(0, 1), rng.uniform(*saturation), rng.uniform(*brightness)])

        if j < len(cfg.PEAK_COLORS) and cfg.PEAK_COLORS[j] is not None:
            colors.append(cfg.PEAK_COLORS[j])
        else:
            colors.append(random_color)

        if j < len(cfg.PEAK_NAMES) and cfg.PEAK_NAMES[j] is not None:
            names.append(cfg.PEAK_NAMES[j])
        else:
            names.append(f"Peak {j+1}")

    return colors, names

def peak_legend(ax, ncol=3, fontsize=10, loc='best'):
    # Legend in the same style on every plot; its peak names and colours come from the plotted lines (see peak_styles)
    ax.legend(ncol=ncol, fontsize=fontsize, loc=loc)

def uncertainty_bars(ax, x, y, err, color):
    # Vertical uncertainty bars (y +/- err) on points that are already drawn, in their colour. NaN err = no bar.
    # No caps: matplotlib draws caps as lines, which ref_lines would count as data points
    ax.errorbar(x, y, yerr=err, fmt='none', ecolor=color, elinewidth=1.2, capsize=0, alpha=0.7)

def sample_folder(parent, label):
    # Output folder for one sample inside parent (cfg.SPECTRA_DIR or cfg.PEAKS_DIR),
    # e.g. (cfg.PEAKS_DIR, "10% Doped") -> Output/Peaks/10%_Doped
    folder = parent / label.replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    return folder

def ref_lines(ax):
    # Fits one straight line through every point on a log-log axes, draws it under the data and labels its slope

    ax.set_xscale('log')
    ax.set_yscale('log')

    # Collect every plotted point
    px, py = [], []
    for line in ax.lines:
        x, y = line.get_data()
        px.extend(x)
        py.extend(y)
    px = np.array(px, dtype=float)
    py = np.array(py, dtype=float)

    # Drops NaN and negative points
    ok = (px > 0) & (py > 0)
    px = px[ok]
    py = py[ok]

    # Slope of the best straight line in log-log space
    m = np.polyfit(np.log10(px), np.log10(py), 1)[0]

    # Line height: half the tightest data / line ratio, so it sits under every point
    xs = np.array([px.min(), px.max()])
    y0 = 0.5 * np.min(py / (px / xs[0])**m)
    ys = y0 * (xs / xs[0])**m

    ax.plot(xs, ys, color='tab:orange', lw=4, alpha=0.8, solid_capstyle='round')

    # Slope label, below-right of the line's midpoint
    mid = (np.sqrt(xs[0] * xs[1]), np.sqrt(ys[0] * ys[1]))
    ax.annotate(f'slope = {m:.2f}', mid, xytext=(8, -6), textcoords='offset points',
                color='tab:orange', fontsize=14, ha='left', va='top')

    # Extend the y axis down so the line and its label fit
    ax.set_ylim(bottom=min(ax.get_ylim()[0], ys.min() / 3))

# ==========================================
# Per-Sample Plots
# ==========================================

def plot_spectrum(x, y, peaks, offset, slope, label, power):
    # Raw data, total fit, background and every deconvoluted peak for one power

    # Background line and deconvoluted peaks from fit parameters, each peak drawn on top of the background
    bg = background(x, offset, slope)
    comps = []
    for j in range(0, peaks.shape[0]):
        comps.append(peak_profile(x, peaks[j], j)) # pseudo-Voigt or asymmetric, see fitting.peak_profile
    comps = np.array(comps)
    fit_p = comps + bg

    # Total Fit
    fit_total = bg + comps.sum(axis=0)

    plt.figure(figsize=cfg.FIG_SIZE)

    # Plot raw data, total fit and background
    plt.plot(x, y, 'k.', alpha=0.3, label='Data')
    plt.plot(x, fit_total, 'r-', linewidth=2.5, label='Total Fit Envelope')
    plt.plot(x, bg, 'k-.', linewidth=1.5, label='Background') # Black dash-dot, so it never looks like one of the peaks

    # Plot individual deconvoluted peaks, each with its own colour and name (see peak_styles)
    colors, names = peak_styles(peaks.shape[0])

    for j in range(0, peaks.shape[0]):
        plt.plot(x, fit_p[j], '--', linewidth=2, color=colors[j], label=f'{names[j]}: {peaks[j, 1]:.4f} eV')
        plt.fill_between(x, fit_p[j], alpha=0.2, color=colors[j])

    # Formatting
    title = f"Low-T (55K) {label} Spectral Deconvolution ({power})"

    plt.xlabel('Energy (eV)', fontsize=14, fontweight='bold')
    plt.ylabel('PL Intensity (a.u.)', fontsize=14, fontweight='bold')
    plt.title(title, fontsize=16)
    peak_legend(plt.gca(), ncol=1, fontsize=12, loc='upper right')
    plt.xlim(*cfg.ENERGY_RANGE) # Zoom in on the active region
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    # Plot Saving
    folder = sample_folder(cfg.SPECTRA_DIR, label)
    plt.savefig(folder / (f"{power}".replace(" ", "_") + ".png"), dpi=cfg.DPI, bbox_inches="tight")
    plt.close()

def plot_peakIntensity_powers(powers_mw, areas, area_errs, label):
    # Integrated intensity J (peak area, see fitting.peak_area) vs power with uncertainty bars, as a semi-log figure
    # (peaks_linear) and a log-log figure (peaks_log). Same points on both, only the power axis differs

    n = areas.shape[1]
    colors, names = peak_styles(n)

    pow_lin = plt.figure(figsize=cfg.FIG_SIZE)
    pow_log = plt.figure(figsize=cfg.FIG_SIZE)
    ax_lin = pow_lin.add_subplot()
    ax_log = pow_log.add_subplot()

    for ax in (ax_lin, ax_log):
        for j in range(0, n):
            ax.plot(powers_mw, areas[:, j], 'o-', color=colors[j], label=names[j])
            uncertainty_bars(ax, powers_mw, areas[:, j], area_errs[:, j], colors[j])

    # Formatting
    for ax in (ax_lin, ax_log):
        ax.set_ylabel('Integrated intensity J (log a.u.)')
        ax.set_title(f"{label} Integrated Intensity vs Power")
        peak_legend(ax)
        ax.grid(True, linestyle='--', alpha=0.4)
    ax_log.set_xscale('log')
    ax_log.set_yscale('log')
    ax_log.set_xlabel('Power (log mW)')

    ax_lin.set_yscale('log')
    ax_lin.set_xlabel('Power (mW)')

    # Plot Saving (into the sample's own folder; _linear / _log keep the two file names apart)
    folder = sample_folder(cfg.PEAKS_DIR, label)
    for fig, tag in ((pow_lin, "linear"), (pow_log, "log")):
        fig.savefig(folder / f"peaks_{tag}.png", dpi=cfg.DPI, bbox_inches="tight")
        plt.close(fig)

def plot_peakExponents_powers(centres, alpha, alpha_errs, label):
    # Local power-law exponent alpha = d ln J / d ln P of every peak vs power with uncertainty bars (see
    # fitting.local_exponent), with alpha = 1 (linear), 2 (quadratic) and 4 marked. Each point sits at the centre power
    # of its window

    n = alpha.shape[1]
    colors, names = peak_styles(n)

    exp_fig = plt.figure(figsize=cfg.FIG_SIZE)
    ax = exp_fig.add_subplot()

    for j in range(0, n):
        ax.plot(centres, alpha[:, j], 'o-', color=colors[j], label=names[j])
        uncertainty_bars(ax, centres, alpha[:, j], alpha_errs[:, j], colors[j])

    # Reference exponents: linear (single excitons), quadratic (two excitons at once, e.g. biexcitons) and quartic
    for a, name in ((1, 'linear'), (2, 'quadratic'), (4, 'quartic')):
        ax.axhline(a, color='gray', linestyle='--', linewidth=1.5)
        ax.text(1.0, a, f' {name}', transform=ax.get_yaxis_transform(), va='center', color='gray', fontsize=10)
    ax.axhline(0, color='k', linewidth=0.8) # Below 0 the peak's area falls as the power rises

    # Formatting
    ax.set_xscale('log')
    ax.set_xlabel('Power (log mW), centre of each window')
    ax.set_ylabel(r'Local exponent $\alpha = d\ln J\,/\,d\ln P$')
    ax.set_title(f"{label} Local Power-Law Exponent vs Power")
    peak_legend(ax)
    ax.grid(True, linestyle='--', alpha=0.4)

    # Plot Saving
    folder = sample_folder(cfg.PEAKS_DIR, label)
    exp_fig.savefig(folder / "peaks_exponent.png", dpi=cfg.DPI, bbox_inches="tight")
    plt.close(exp_fig)

def plot_peakCentres_powers(powers_mw, cens, cen_errs, label):
    # Peak centre vs power with uncertainty bars (cens, cen_errs rows: powers, columns: peaks)

    n = cens.shape[1]
    colors, names = peak_styles(n)

    pos = plt.figure(figsize=cfg.FIG_SIZE)
    ax_pos = pos.add_subplot()

    for j in range(0, n):
        ax_pos.plot(powers_mw, cens[:, j], 'o-', color=colors[j], label=names[j])
        uncertainty_bars(ax_pos, powers_mw, cens[:, j], cen_errs[:, j], colors[j])

    # Formatting
    ax_pos.set_xlabel('Power (mW)')
    ax_pos.set_ylabel('Peak centre (eV)')
    ax_pos.set_title(f"{label} Peak Centre vs Power")
    peak_legend(ax_pos)
    ax_pos.grid(True, linestyle='--', alpha=0.4)

    # Plot Saving
    folder = sample_folder(cfg.PEAKS_DIR, label)
    pos.savefig(folder / "peaks_position.png", dpi=cfg.DPI, bbox_inches="tight")
    plt.close(pos)

# ==========================================
# Figure Compositions
# ==========================================

def plot_comp_peakIntensity(results, samples, labels, file_name):
    # Integrated intensity J (peak area, see fitting.peak_area) vs power with uncertainty bars for several samples:
    # one row per sample, semi-log on the left, log-log on the right

    # Skip the figure if one of its samples was not run (see SAMPLES in config)
    for k in samples:
        if k not in results:
            print(f"plot_comp_peakIntensity(): skipping {file_name}, sample {k} was not run")
            return

    n = results[samples[0]]["areas"].shape[1]
    colors, names = peak_styles(n)
    letters = "abcdefghijklmnopqrstuvwxyz"

    # squeeze=False keeps axs 2D (rows x columns) even for a single sample
    fig, axs = plt.subplots(len(samples), 2, figsize=(14, 4.5 * len(samples)), squeeze=False)

    for r in range(0, len(samples)):
        k = samples[r]
        powers_mw = results[k]["powers"]
        areas = results[k]["areas"]
        area_errs = results[k]["area_errs"]

        for c in range(0, 2):
            ax = axs[r, c]

            for j in range(0, n):
                ax.plot(powers_mw, areas[:, j], 'o-', ms=4, color=colors[j], label=names[j])
                uncertainty_bars(ax, powers_mw, areas[:, j], area_errs[:, j], colors[j])
            ax.set_yscale('log')

            # Right column: log-log with fitted slope
            if c == 1:
                ax.set_xscale('log')
                ref_lines(ax)

            # Panel letter and sample in the bottom right corner, e.g. "(a) 0% Li @ 55 K"
            letter = letters[2 * r + c]
            ax.text(0.97, 0.05, f'({letter}) {labels[k]} @ 55 K', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
            ax.grid(True, ls='--', alpha=0.4)

    # Formatting
    axs[-1, 0].set_xlabel('Power (mW)')     # Same axis labels as the per-sample plot_peakIntensity_powers figures
    axs[-1, 1].set_xlabel('Power (log mW)')
    for ax in axs[:, 0]:
        ax.set_ylabel('Integrated intensity J (log a.u.)')
    peak_legend(axs[0, 0], fontsize=9, loc='center right')

    # Plot Saving
    folder = cfg.OUTPUT_DIR / "Compositions"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / file_name, dpi=cfg.DPI, bbox_inches='tight')
    plt.close(fig)

# ==========================================
# Fit Diagnostics
# ==========================================

def log_edges(values):
    # Cell edges for a heatmap row or column at each of values (powers): halfway between neighbours on a log axis,
    # and as far again beyond the first and last
    log_v = np.log(np.asarray(values, dtype=float))
    return np.exp(np.r_[log_v[0] - 0.5 * (log_v[1] - log_v[0]), 0.5 * (log_v[1:] + log_v[:-1]),
                        log_v[-1] + 0.5 * (log_v[-1] - log_v[-2])])

def power_axis(ax, powers_mw, edges, ylabel):
    # Log power axis of a heatmap with plain-number labels (2, 5, 10, ... instead of 10^1), the highest power always labelled

    # ==========================================
    # Settings
    # ==========================================

    power_ticks = (2, 5, 10, 20, 50, 100, 200) # Power axis labels (mW)

    ax.set_yscale('log')
    ticks = []
    for p in power_ticks:
        if edges[0] <= p <= edges[-1]:
            ticks.append(p)
    ticks.append(powers_mw[-1])
    tick_labels = []
    for p in ticks:
        tick_labels.append(f"{p:.0f}")
    ax.set_yticks(ticks, labels=tick_labels)
    ax.minorticks_off()
    ax.set_ylabel(ylabel)

def residual_panel(ax, sample, label):
    # One sample's residual heatmap (see plot_residualHeatmap) on ax, colour limit +/- RESIDUAL_CLIP noise units (config).
    # Returns the heatmap, for the colour bar
    n = sample["peaks"].shape[1]
    colors, names = peak_styles(n)
    x = sample["energy"]
    powers_mw = np.array(sample["powers"])

    # Cell edges: halfway between neighbouring energies, and halfway (on the log axis) between neighbouring powers
    x_edges = np.r_[x[0] - 0.5 * (x[1] - x[0]), 0.5 * (x[1:] + x[:-1]), x[-1] + 0.5 * (x[-1] - x[-2])]
    p_edges = log_edges(powers_mw)

    mesh = ax.pcolormesh(x_edges, p_edges, sample["residuals"], cmap=cfg.HEATMAP_CMAP, vmin=-cfg.RESIDUAL_CLIP,
                         vmax=cfg.RESIDUAL_CLIP)
    power_axis(ax, powers_mw, p_edges, f"{label}\nPower (mW)")

    # Peak names along the top, in their colours, at each peak's highest-power position
    top = ax.secondary_xaxis('top')
    top.set_xticks(sample["peaks"][-1, :, 1], labels=names, fontsize=8)
    top_labels = top.get_xticklabels()
    for j in range(0, n):
        top_labels[j].set_color(colors[j])
    return mesh

def ratio_title(quantity):
    # Name of each quantity whose uncertainties are compared (see UNCERTAINTY_COMP in config)
    if quantity == "area":
        return "Area J"
    if quantity == "alpha":
        return r"Exponent $\alpha$"
    return "Centre"

def ratio_panel(ax, sample, label, quantity):
    # One sample's Monte Carlo / linearized uncertainty ratio of one quantity ("area", "alpha" or "centre", see
    # plot_uncertaintyComparison) on ax: peaks across, powers up (window centres for alpha), on a log colour scale from
    # 1 / RATIO_CLIP to RATIO_CLIP (config). Grey where there is no bar (undetected or garbage points). Returns the heatmap,
    # for the colour bar
    ratio = sample["uncertainty_ratio"][quantity] # [power or window, peak]
    n = ratio.shape[1]
    colors, names = peak_styles(n)

    rows = np.array(sample["powers"])
    ylabel = f"{label}\nPower (mW)"
    if quantity == "alpha":
        rows = np.array(sample["exp_powers"])
        ylabel = f"{label}\nWindow centre (mW)"
    p_edges = log_edges(rows)

    ax.set_facecolor('0.85') # Shows through where the ratio is NaN
    mesh = ax.pcolormesh(np.arange(n + 1) - 0.5, p_edges, ratio, cmap=cfg.HEATMAP_CMAP,
                         norm=LogNorm(vmin=1 / cfg.RATIO_CLIP, vmax=cfg.RATIO_CLIP))
    power_axis(ax, rows, p_edges, ylabel)

    # Peak names along the bottom, in their colours
    ax.set_xticks(np.arange(n), labels=names, fontsize=8)
    tick_labels = ax.get_xticklabels()
    for j in range(0, n):
        tick_labels[j].set_color(colors[j])
    return mesh

def ratio_colorbar(fig, mesh, axs, location):
    # Colour bar of the uncertainty ratio panels: log scale with plain-number ticks (1/4 ... 4), and which way is which
    clip = cfg.RATIO_CLIP
    ticks = []
    tick_labels = []
    value = 1.0 / clip
    while value <= clip * 1.0001:
        ticks.append(value)
        if value < 1:
            tick_labels.append(f"1/{1 / value:.0f}")
        else:
            tick_labels.append(f"{value:.0f}")
        value = value * 2
    bar = fig.colorbar(mesh, ax=axs, extend='both', shrink=0.6, location=location,
                       label="Monte Carlo / linearized uncertainty\n(red: Monte Carlo larger, blue: smaller, grey: no bar)")
    bar.set_ticks(ticks, labels=tick_labels)
    bar.minorticks_off()

def plot_residualHeatmap(results, samples, labels, file_name):
    # Noise-normalised residual r = (measured - fit) / noise at that point (see fitting.point_noise) of every power and
    # energy, one panel per sample. Where the fit is right r is pure noise: grainy, no pattern, mostly within +/-2.
    # A band of one colour along energy or across powers is misfit the fit could still take up: red = data above the fit
    # (missing intensity, e.g. a line not in the template), blue = fit above the data. Peak names at the top are each
    # peak's highest-power position. Colour scale: HEATMAP_CMAP and RESIDUAL_CLIP in config

    # Skip the figure if one of its samples was not run (see SAMPLES in config)
    for k in samples:
        if k not in results:
            print(f"plot_residualHeatmap(): skipping {file_name}, sample {k} was not run")
            return

    fig, axs = plt.subplots(len(samples), 1, figsize=(12, 1.5 + 2.6 * len(samples)), sharex=True, squeeze=False,
                            layout='constrained')

    for r in range(0, len(samples)):
        k = samples[r]
        mesh = residual_panel(axs[r, 0], results[k], labels[k])

    # Formatting
    axs[-1, 0].set_xlabel('Energy (eV)')
    fig.colorbar(mesh, ax=axs[:, 0], label=r'$r = (I_{meas} - I_{fit})\,/\,\sigma_I$', extend='both', shrink=0.6)
    fig.suptitle('Noise-Normalised Fit Residual')

    # Plot Saving
    cfg.EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.EXTRA_DIR / file_name, dpi=cfg.DPI, bbox_inches='tight')
    plt.close(fig)

def plot_uncertaintyComparison(results, samples, labels, quantities, file_name):
    # Monte Carlo / linearized ratio of the uncertainty bars (FIT_ASSESSMENT in config) of every quantity in quantities
    # (UNCERTAINTY_COMP in config): any of "area" (J), "alpha" (local exponent) and "centre", one column each, left to
    # right in that order, and one row per sample; peaks across and powers up in every panel. 1 (white) = the two methods
    # agree; red = the Monte Carlo bar is bigger (the linearized one is too small: peaks that can trade area, limits,
    # other equally good fits); blue = smaller. Saved as file_name in Output/Extra (see UNCERTAINTY_COMP_NAME in config).
    # Colour scale: HEATMAP_CMAP and RATIO_CLIP in config

    if len(quantities) == 0:
        print(f"plot_uncertaintyComparison(): skipping {file_name}, no quantity to compare (UNCERTAINTY_COMP in config)")
        return
    for quantity in quantities:
        if quantity not in ("area", "alpha", "centre"):
            print(f'plot_uncertaintyComparison(): skipping {file_name}, quantity {quantity!r} must be "area", "alpha" or "centre" (UNCERTAINTY_COMP in config)')
            return

    # Skip the figure if one of its samples was not run, or ran without both uncertainty methods
    for k in samples:
        if k not in results or "uncertainty_ratio" not in results[k]:
            print(f"plot_uncertaintyComparison(): skipping {file_name}, sample {k} has no Monte Carlo and linearized uncertainties (needs FIT_ASSESSMENT and JOINT_FIT in config)")
            return

    # Each row shares its power axis, so the same power lines up across the quantities
    fig, axs = plt.subplots(len(samples), len(quantities), figsize=(2 + 5 * len(quantities), 1.5 + 2.6 * len(samples)),
                            sharey='row', squeeze=False, layout='constrained')

    for c in range(0, len(quantities)):
        quantity = quantities[c]
        for r in range(0, len(samples)):
            k = samples[r]
            mesh = ratio_panel(axs[r, c], results[k], labels[k], quantity)
            if c > 0:
                axs[r, c].set_ylabel('') # The row's power axis is labelled once, on the left
        axs[0, c].set_title(ratio_title(quantity)) # Column titles

    # Formatting
    ratio_colorbar(fig, mesh, axs.ravel().tolist(), 'right')
    fig.suptitle('Uncertainty Comparison')

    # Plot Saving
    cfg.EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.EXTRA_DIR / file_name, dpi=cfg.DPI, bbox_inches='tight')
    plt.close(fig)

def plot_fitAssessment(results, samples, labels, panels, file_name):
    # Fit diagnostics side by side, one row per sample: panels names what goes left to right, any of "residual" (the
    # residual heatmap, see plot_residualHeatmap) and "area", "alpha", "centre" (Monte Carlo / linearized uncertainty
    # ratio, see plot_uncertaintyComparison). Each row shares its power axis, so misfit and uncertainty trouble at the same
    # power line up. Colour scales: HEATMAP_CMAP, RESIDUAL_CLIP and RATIO_CLIP in config, the same as the plots on their own

    # ==========================================
    # Settings
    # ==========================================

    residual_width = 3.0 # Width of the residual column next to a ratio column (1)

    # Skip the figure if one of its samples was not run, or a ratio panel has no Monte Carlo to compare with
    for k in samples:
        if k not in results:
            print(f"plot_fitAssessment(): skipping {file_name}, sample {k} was not run")
            return
        for panel in panels:
            if panel != "residual" and "uncertainty_ratio" not in results[k]:
                print(f"plot_fitAssessment(): skipping {file_name}, sample {k} has no Monte Carlo and linearized uncertainties (needs FIT_ASSESSMENT and JOINT_FIT in config)")
                return
    for panel in panels:
        if panel not in ("residual", "area", "alpha", "centre"):
            print(f'plot_fitAssessment(): skipping {file_name}, panel {panel!r} must be "residual", "area", "alpha" or "centre"')
            return

    widths = []
    for panel in panels:
        if panel == "residual":
            widths.append(residual_width)
        else:
            widths.append(1.0)

    fig, axs = plt.subplots(len(samples), len(panels), figsize=(3.5 * sum(widths) + 2, 1.5 + 2.6 * len(samples)),
                            sharey='row', squeeze=False, layout='constrained', gridspec_kw={'width_ratios': widths})

    residual_mesh = None
    ratio_mesh = None
    ratio_cols = []
    for c in range(0, len(panels)):
        panel = panels[c]
        for r in range(0, len(samples)):
            k = samples[r]
            if panel == "residual":
                residual_mesh = residual_panel(axs[r, c], results[k], labels[k])
            else:
                ratio_mesh = ratio_panel(axs[r, c], results[k], labels[k], panel)
            if c > 0:
                axs[r, c].set_ylabel('') # The row's power axis is labelled once, on the left

        # Column titles and x labels
        if panel == "residual":
            axs[0, c].set_title('Fit residual', pad=20) # Above the peak names
            axs[-1, c].set_xlabel('Energy (eV)')
            for r in range(0, len(samples) - 1):
                axs[r, c].tick_params(labelbottom=False) # Same energy axis in every row
        else:
            axs[0, c].set_title(f'{ratio_title(panel)} uncertainty')
            ratio_cols.append(c)

    # Colour bars under their columns
    if residual_mesh is not None:
        fig.colorbar(residual_mesh, ax=axs[:, panels.index("residual")], location='bottom', extend='both', shrink=0.6,
                     label=r'$r = (I_{meas} - I_{fit})\,/\,\sigma_I$')
    if ratio_mesh is not None:
        ratio_colorbar(fig, ratio_mesh, axs[:, ratio_cols].ravel().tolist(), 'bottom')
    fig.suptitle('Fit Assessment')

    # Plot Saving
    cfg.EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.EXTRA_DIR / file_name, dpi=cfg.DPI, bbox_inches='tight')
    plt.close(fig)
