"""Model definitions: one self-contained file per architecture family."""

from .image_encoder_patch import PatchImageEncoder
from .matting_birefnet import BiRefNet
from .matting_patch import BackgroundRemoverMixin, PatchMattingModel
from .modeling_utils import ModelMixin
from .transformer_trellis2 import Trellis2FlowTransformer
from .transformer_triposg import TripoSGTransformer
from .upsampler_naf import NAFUpsampler
from .vae_trellis2 import Trellis2SparseDecoder, Trellis2StructureDecoder
from .vae_triposg import TripoSGVAE
from .transformer_sparseflow import SparseFlowTransformer, StructureFlowTransformer
from .vae_sparseflow import SparsePBRDecoder, SparseSDFVAE
