"""Headless plots of trajectories and experiment statistics."""


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_trajectory(output, result, config, parameters, neuron_type):
    plt = pyplot()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    times = [s.time_ms for s in result.samples]
    axes[0].plot(times, [parameters.threshold if s.spike else s.v_mv for s in result.samples], lw=0.8)
    axes[0].set(ylabel="v (mV)", title=f"{neuron_type}: {config.method}, sigma={config.noise_amplitude}, dt={config.dt_ms} ms")
    axes[1].plot(times, [s.u for s in result.samples], lw=0.8)
    axes[1].set_ylabel("u (model units)")
    axes[2].step([0, config.current_start_ms, config.duration_ms], [0, config.current, config.current], where="post")
    axes[2].set(ylabel="I (model units)", xlabel="Time (ms)")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "trajectory.png", dpi=160)
    plt.close(fig)


def plot_regimes(output, examples):
    plt = pyplot()
    fig, axes = plt.subplots(len(examples), 1, sharex=True, figsize=(11, 9), squeeze=False)
    for ax, (kind, result, config, parameters) in zip(axes[:, 0], examples):
        ax.plot([s.time_ms for s in result.samples],
            [parameters.threshold if s.spike else s.v_mv for s in result.samples], lw=0.7)
        ax.set(ylabel=f"{kind}\nv (mV)", title=f"{kind}: {len(result.spike_times_ms)} spikes, I={config.current}")
        ax.axvline(config.current_start_ms, color="gray", ls="--", lw=0.8)
        ax.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(output / "regimes.png", dpi=160)
    plt.close(fig)


def selected_records(groups, kind, sigma, finest):
    key = (kind, sigma, finest, "euler_maruyama")
    return groups.get(key) or next((v for k, v in groups.items() if k[:3] == key[:3]), [])


def plot_ensemble(output, groups, summary):
    plt = pyplot()
    kinds = sorted({key[0] for key in groups})
    noises = sorted({key[1] for key in groups})
    finest = min(key[2] for key in groups)
    for name in ("raster", "isi_histograms"):
        fig, axes = plt.subplots(len(kinds), len(noises), figsize=(14, 9), squeeze=False)
        for row, kind in enumerate(kinds):
            for col, sigma in enumerate(noises):
                ax = axes[row, col]
                records = selected_records(groups, kind, sigma, finest)
                if name == "raster":
                    ax.eventplot([r[1] for r in records], linewidths=0.6)
                    ax.set(xlabel="Time (ms)", ylabel="Trial index")
                else:
                    isi = [b-a for _, times in records for a, b in zip(times, times[1:])]
                    if isi:
                        ax.hist(isi, bins=20)
                    ax.set(xlabel="ISI (ms)", ylabel="Count")
                method = records[0][0]["method"] if records else ""
                ax.set_title(f"{kind}, sigma={sigma}, dt={finest}, {method}", fontsize=9)
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)
    metrics = [("spike_count_mean", "Spike count"), ("isi_mean_ms_mean", "Mean ISI (ms)"),
        ("first_spike_ms_std", "First spike jitter (ms)"), ("voltage_rmse_mv_mean", "Voltage RMSE (mV)"),
        ("ordinal_spike_time_rmse_ms_mean", "Ordinal spike time RMSE (ms)"),
        ("simulation_seconds_mean", "Solver time (s)")]
    for kind in kinds:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, (metric, label) in zip(axes.flat, metrics):
            for sigma in noises:
                for method in sorted({r["method"] for r in summary}):
                    records = sorted([r for r in summary if r["neuron_type"] == kind
                        and r["noise_amplitude"] == sigma and r["method"] == method], key=lambda r: r["dt_ms"])
                    valid = [r for r in records if r.get(metric) is not None]
                    if valid:
                        ax.plot([r["dt_ms"] for r in valid], [r[metric] for r in valid], marker="o",
                            label=f"{method}, sigma={sigma}")
            ax.set(xlabel="dt (ms)", ylabel=label)
            ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"{kind}: paired Brownian paths; fine Heun reference")
        fig.tight_layout()
        fig.savefig(output / f"metrics_{kind}.png", dpi=150)
        plt.close(fig)
