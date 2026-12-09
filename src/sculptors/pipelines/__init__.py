"""Pipelines: one folder per model family, one class per task."""

from .outputs import ImageTo3DGSOutput, ImageTo3DOutput, MeshOutput, TextTo3DOutput
from .pipeline_utils import ImageTo3DGSPipeline, ImageTo3DPipeline, MeshTexturingPipeline, MeshToMeshPipeline, TextTo3DPipeline
from .hunyuan3d import Hunyuan3D2MVPipeline, Hunyuan3D2Pipeline, Hunyuan3DImageProcessor, Hunyuan3DMeshProcessor, Hunyuan3DPipeline
from .idol import IdolImageProcessor, IdolPipeline
from .pixal3d import Pixal3DImageProcessor, Pixal3DMeshProcessor, Pixal3DPipeline
from .trellis import TrellisMeshProcessor, TrellisTextTo3DPipeline
from .triflow import TriFlowMeshProcessor, TriFlowPipeline
from .trellis2 import Trellis2ImageProcessor, Trellis2MeshProcessor, Trellis2Pipeline
from .triposg import TripoSGImageProcessor, TripoSGMeshProcessor, TripoSGPipeline
from .task import TASKS, TaskPipeline, pipeline
