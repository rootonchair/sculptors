"""Model definitions, grouped by kind as in diffusers: one folder per kind, one self-contained file per architecture family."""

from .autoencoders import AutoencoderKLFlux2Encoder, Direct3DS2SparseVAE, Hunyuan3DShapeVAE, IdolGaussianDecoder, IdolOctreeDecoder, Trellis2SparseDecoder, Trellis2StructureDecoder, TrellisMeshDecoder, TripoSGVAE
from .matting import BackgroundRemoverMixin, BiRefNet
from .modeling_outputs import DecoderOutput, EncoderOutput, SegmentationOutput, SparseDecoderOutput, TransformerOutput, UpsamplerOutput
from .modeling_utils import ModelMixin
from .transformers import Trellis2FlowTransformer, TrellisLatentFlowTransformer, TrellisStructureFlowTransformer, TriFlowTransformer, TripoSGTransformer, Hunyuan3DTransformer, Hunyuan3D2Transformer, IdolTransformer
from .upsamplers import NAFUpsampler
