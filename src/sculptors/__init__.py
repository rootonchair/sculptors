"""sculptors: one diffusers-style API for open 3D generation models."""

__version__ = "0.1.0.dev0"

from . import eval, geom, raster, sparse  # noqa: A004
from .pipelines.pipeline_utils import Pipeline
from .utils.outputs import BaseOutput
from .sparse import SparseTensor
from .utils.gaussians import Gaussians
from .utils.mesh import Material, Mesh
from .utils.sdf import SDFGrid
from .configuration_utils import ConfigMixin, FrozenDict, register_to_config
from .models import (
    BackgroundRemoverMixin,
    DecoderOutput,
    EncoderOutput,
    ModelMixin,
    SegmentationOutput,
    SparseDecoderOutput,
    TransformerOutput,
    UpsamplerOutput,
    Direct3DS2SparseVAE,
    AutoencoderKLFlux2Encoder,
    Hunyuan3DShapeVAE,
    Hunyuan3DTransformer,
    Hunyuan3D2Transformer,
    IdolGaussianDecoder,
    IdolOctreeDecoder,
    IdolTransformer,
    NAFUpsampler,
    BiRefNet,
    Trellis2FlowTransformer,
    Trellis2SparseDecoder,
    Trellis2StructureDecoder,
    TrellisLatentFlowTransformer,
    TrellisMeshDecoder,
    TrellisStructureFlowTransformer,
    TriFlowTransformer,
    TripoSGTransformer,
    TripoSGVAE,
)
from .pipelines import (
    Hunyuan3DImageProcessor,
    Hunyuan3DMeshProcessor,
    Hunyuan3DPipeline,
    Hunyuan3D2MVPipeline,
    Hunyuan3D2Pipeline,
    IdolImageProcessor,
    IdolPipeline,
    ImageTo3DGSOutput,
    ImageTo3DGSPipeline,
    ImageTo3DOutput,
    ImageTo3DPipeline,
    MeshTexturingPipeline,
    MeshToMeshPipeline,
    MeshOutput,
    Pixal3DImageProcessor,
    Pixal3DMeshProcessor,
    Pixal3DPipeline,
    TextTo3DOutput,
    TextTo3DPipeline,
    Trellis2ImageProcessor,
    Trellis2MeshProcessor,
    Trellis2Pipeline,
    TrellisMeshProcessor,
    TrellisTextTo3DPipeline,
    TriFlowMeshProcessor,
    TriFlowPipeline,
    TripoSGImageProcessor,
    TripoSGMeshProcessor,
    TripoSGPipeline,
    pipeline,
)
from .image_processor import ImageProcessor
from .mesh_processor import DualGridMeshProcessor, FlexiCubesMeshProcessor, MeshProcessor, SDFMeshProcessor
from .processing_utils import AutoMeshImageProcessor, BatchFeature, BaseProcessor
from .schedulers import FlowMatchConsistencyScheduler, FlowMatchEulerScheduler, FlowMatchHeunScheduler, SchedulerMixin, SchedulerOutput, classifier_free_guidance
from .sparse import get_backend, set_backend
from .utils import export_to_glb, export_to_obj, export_to_ply, load_image, load_mesh, logging, randn_tensor
