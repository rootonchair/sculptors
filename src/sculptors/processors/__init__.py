"""Processors: each model's input preparation as one object."""

from .image_processing import ImageProcessor
from .mesh_processing import MeshProcessor
from .processing_utils import AutoProcessor, BatchFeature, ProcessorMixin
