"""Autoencoders and decoders: latents to and from a shape or its attributes."""

from .autoencoder_direct3d_s2 import Direct3DS2SparseVAE
from .autoencoder_hunyuan3d import Hunyuan3DShapeVAE
from .autoencoder_idol import IdolGaussianDecoder, IdolOctreeDecoder
from .autoencoder_kl_flux2 import AutoencoderKLFlux2Encoder
from .autoencoder_trellis import TrellisMeshDecoder
from .autoencoder_trellis2 import Trellis2SparseDecoder, Trellis2StructureDecoder
from .autoencoder_triposg import TripoSGVAE
