"""Pipelines: one folder per model family, one class per task."""

from .classical import ClassicalRetopologyPipeline
from .outputs import ImageTo3DOutput, MeshOutput, TextTo3DOutput
from .pipeline_image_to_clean_asset import ImageToCleanAssetPipeline
from .pipeline_utils import ImageTo3DPipeline, MeshTexturingPipeline, MeshToMeshPipeline, TextTo3DPipeline
from .pixal3d import Pixal3DPipeline
from .trellis2 import Trellis2ImageProcessor, Trellis2Pipeline
from .triposg import TripoSGImageProcessor, TripoSGPipeline
from .task import TASKS, TaskPipeline, pipeline
