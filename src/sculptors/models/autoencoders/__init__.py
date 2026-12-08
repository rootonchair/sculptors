"""Autoencoders and decoders: latents to and from a shape or its attributes."""

from .autoencoder_trellis import TrellisMeshDecoder
from .autoencoder_trellis2 import Trellis2SparseDecoder, Trellis2StructureDecoder
from .autoencoder_triposg import TripoSGVAE
