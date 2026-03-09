"""Waveguide mode solver with explicit uniform grid spacing per axis."""

from __future__ import annotations

import numpy as np
import pydantic.v1 as pydantic
import tidy3d as td
from gplugins.tidy3d.materials import get_medium
from gplugins.tidy3d.modes import Waveguide
from tidy3d.components.base import cached_property
from tidy3d.components.grid.grid_spec import GridSpec, UniformGrid
from tidy3d.plugins.waveguide.rectangular_dielectric import RectangularDielectric


class RectangularDielectricUniform(RectangularDielectric):
    """RectangularDielectric variant using a fully uniform grid."""

    dl_x: float = pydantic.Field(..., gt=0)
    dl_y: float = pydantic.Field(..., gt=0)
    dl_z: float = pydantic.Field(..., gt=0)

    @cached_property
    def grid_spec(self) -> GridSpec:
        return GridSpec(
            grid_x=UniformGrid(dl=self.dl_x),
            grid_y=UniformGrid(dl=self.dl_y),
            grid_z=UniformGrid(dl=self.dl_z),
        )


class WaveguideUniformGrid(Waveguide):
    """Drop-in Waveguide replacement with explicit uniform dx/dy/dz."""

    dl_x: float = pydantic.Field(..., gt=0)
    dl_y: float = pydantic.Field(..., gt=0)
    dl_z: float = pydantic.Field(..., gt=0)

    @property
    def waveguide(self):
        """Tidy3D waveguide used by this instance."""
        if not hasattr(self, "_waveguide"):
            if isinstance(self.core_material, td.CustomMedium | td.Medium):
                core_medium = self.core_material
            else:
                core_medium = get_medium(self.core_material)

            if isinstance(self.clad_material, td.CustomMedium | td.Medium):
                clad_medium = self.clad_material
            else:
                clad_medium = get_medium(self.clad_material)

            if self.box_material:
                if isinstance(self.box_material, td.CustomMedium | td.Medium):
                    box_medium = self.box_material
                else:
                    box_medium = get_medium(self.box_material)
            else:
                box_medium = None

            freq0 = td.C_0 / np.mean(self.wavelength)
            n_core = core_medium.eps_model(freq0) ** 0.5
            n_clad = clad_medium.eps_model(freq0) ** 0.5

            sidewall_medium = (
                td.Medium.from_nk(
                    n=n_clad.real, k=n_clad.imag + self.sidewall_k, freq=freq0
                )
                if self.sidewall_k != 0.0
                else None
            )
            surface_medium = (
                td.Medium.from_nk(
                    n=n_clad.real, k=n_clad.imag + self.surface_k, freq=freq0
                )
                if self.surface_k != 0.0
                else None
            )

            mode_spec = td.ModeSpec(
                num_modes=self.num_modes,
                target_neff=n_core.real,
                bend_radius=self.bend_radius,
                bend_axis=1,
                num_pml=(12, 12) if self.bend_radius else (0, 0),
                precision=self.precision,
                group_index_step=self.group_index_step,
            )

            self._waveguide = RectangularDielectricUniform(
                wavelength=self.wavelength,
                core_width=self.core_width,
                core_thickness=self.core_thickness,
                core_medium=core_medium,
                clad_medium=clad_medium,
                box_medium=box_medium,
                slab_thickness=self.slab_thickness,
                clad_thickness=self.clad_thickness,
                box_thickness=self.box_thickness,
                side_margin=self.side_margin,
                sidewall_angle=self.sidewall_angle,
                sidewall_thickness=self.sidewall_thickness,
                sidewall_medium=sidewall_medium,
                surface_thickness=self.surface_thickness,
                surface_medium=surface_medium,
                propagation_axis=2,
                normal_axis=1,
                mode_spec=mode_spec,
                dl_x=self.dl_x,
                dl_y=self.dl_y,
                dl_z=self.dl_z,
            )

        return self._waveguide
