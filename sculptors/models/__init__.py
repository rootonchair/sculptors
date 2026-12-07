"""Model definitions: one self-contained file per architecture family."""

from .matting_birefnet import BiRefNet
from .matting_utils import BackgroundRemoverMixin
from .modeling_outputs import DecoderOutput, EncoderOutput, SegmentationOutput, SparseDecoderOutput, TransformerOutput, UpsamplerOutput
from .modeling_utils import ModelMixin
from .transformer_trellis2 import Trellis2FlowTransformer
from .transformer_triposg import TripoSGTransformer
from .upsampler_naf import NAFUpsampler
from .vae_trellis2 import Trellis2SparseDecoder, Trellis2StructureDecoder
from .vae_triposg import TripoSGVAE
