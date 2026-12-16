"""PilotBind: Pilot-Coupled Spectral Gaussian CDMA Forgery-Evident Diffusion Watermarking."""

from .carrier import BlindGSPP, dct_radial_grid, dct_to_latent, haar_ll_2x2, latent_to_dct
from .channel import PilotBindChannel, PilotBindConfig, DEFAULT_SPECTRAL_BANDS
from .descriptors import (
    lipschitz_certified_upper_bound,
    physical_lf_descriptor,
    physical_lf_descriptor_torch,
    unit_center_normalize,
)

__all__ = [
    "BlindGSPP",
    "DEFAULT_SPECTRAL_BANDS",
    "PilotBindChannel",
    "PilotBindConfig",
    "dct_radial_grid",
    "dct_to_latent",
    "haar_ll_2x2",
    "latent_to_dct",
    "lipschitz_certified_upper_bound",
    "physical_lf_descriptor",
    "physical_lf_descriptor_torch",
    "unit_center_normalize",
]
