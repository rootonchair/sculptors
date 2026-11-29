"""Model definitions: one self-contained file per architecture family."""

from .image_encoder_patch import PatchImageEncoder
from .matting_birefnet import BiRefNet
from .matting_patch import BackgroundRemoverMixin, PatchMattingModel
from .modeling_utils import ModelMixin
from .transformer_triposg import TripoSGTransformer
from .vae_triposg import TripoSGVAE
from .transformer_sparseflow import SparseFlowTransformer, StructureFlowTransformer
from .vae_sparseflow import SparsePBRDecoder, SparseSDFVAE
