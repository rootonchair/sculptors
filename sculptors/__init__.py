"""sculptors: one diffusers-style API for open 3D generation models."""

__version__ = "0.1.0.dev0"

from . import eval, geom, raster, sparse, stages  # noqa: A004
from .pipelines.pipeline_utils import Pipeline, PipelineOutput
from .sparse import SparseTensor
from .utils.mesh import Asset, Material, Mesh
from .utils.sdf import SDFGrid
from .models import (
    BackgroundRemoverMixin,
    ModelMixin,
    NAFUpsampler,
    PatchImageEncoder,
    BiRefNet,
    PatchMattingModel,
    SparseFlowTransformer,
    SparsePBRDecoder,
    SparseSDFVAE,
    StructureFlowTransformer,
    Trellis2FlowTransformer,
    Trellis2SparseDecoder,
    Trellis2StructureDecoder,
    TripoSGTransformer,
    TripoSGVAE,
)
from .pipelines import (
    AssetOutput,
    ClassicalRetopologyPipeline,
    ImageToCleanAssetPipeline,
    LatentOutput,
    MeshOutput,
    Pixal3DPipeline,
    RetopologyOutput,
    SDFOutput,
    SparseFlowPipeline,
    SparseFlowShapePipeline,
    SparseFlowTexturePipeline,
    Trellis2ImageProcessor,
    Trellis2Pipeline,
    TripoSGImageProcessor,
    TripoSGPipeline,
    pipeline,
)
from .processors import AutoProcessor, BatchFeature, ImageProcessor, MeshProcessor
from .samplers import FlowMatchEulerSampler, FlowMatchHeunSampler, classifier_free_guidance
from .sparse import get_backend, set_backend
from .utils import export_to_glb, export_to_obj, export_to_ply, load_image, load_mesh, randn_tensor
