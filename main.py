import os
import numpy as np
import matplotlib
import gplugins.tidy3d.materials as mat

from upvfab_design_tools import WaveguideUniformGrid


def _configure_matplotlib_backend() -> bool:
    """Use interactive backend when available; otherwise keep headless backend."""
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if has_display:
        for backend in ("TkAgg", "QtAgg"):
            try:
                matplotlib.use(backend, force=True)
                return True
            except Exception:
                continue
    return False


IS_INTERACTIVE = _configure_matplotlib_backend()
import matplotlib.pyplot as plt


def run_x_axis_convergence_test() -> None:
    wavelength = 1.55
    core_width = 1.2
    core_thickness = 0.3
    num_modes = 4

    dl_y = 0.02
    dl_z = 0.01
    dl_x_sweep = np.array([0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01])

    n_eff_mode0 = []
    for dl_x in dl_x_sweep:
        wg = WaveguideUniformGrid(
            wavelength=wavelength,
            core_width=core_width,
            core_thickness=core_thickness,
            core_material=mat.sin(wavelength),
            clad_material=mat.sio2(wavelength),
            num_modes=num_modes,
            cache_path=".cache/",
            dl_x=float(dl_x),
            dl_y=dl_y,
            dl_z=dl_z,
        )
        neff0 = np.real(wg.n_eff[0])
        n_eff_mode0.append(neff0)
        print(f"dl_x={dl_x:.4f} um -> n_eff(mode0)={neff0:.8f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(dl_x_sweep, n_eff_mode0, marker="o", linewidth=1.5)
    ax.set_xlabel("Grid step dl_x [um]")
    ax.set_ylabel("Effective index n_eff (mode 0)")
    ax.set_title(f"x-axis Grid Convergence (dl_y={dl_y} um, dl_z={dl_z} um)")
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    if IS_INTERACTIVE:
        plt.show()
    else:
        out = "neff_vs_dlx_convergence.png"
        fig.savefig(out, dpi=200)
        print(f"No interactive display backend available. Plot saved to: {out}")


if __name__ == "__main__":
    run_x_axis_convergence_test()
