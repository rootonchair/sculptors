"""Walk the whole API with the dummy pipelines of ``sculptors.testing``, without downloading anything.

SparseFlow is not a model: its weights are random, so the mesh is noise-shaped. This shows the plumbing
(save, load, pipelines sharing a component, the three tasks chained, export), not quality.

    python examples/sparseflow_random_weights.py
"""

import tempfile

import numpy as np
import PIL.Image
import torch

import sculptors as sc
from sculptors.testing import SparseFlowShapePipeline, SparseFlowTexturePipeline, tiny_sparseflow_pipeline

image = PIL.Image.fromarray((np.random.RandomState(0).rand(96, 96, 3) * 255).astype(np.uint8))

with tempfile.TemporaryDirectory() as repo:
    tiny_sparseflow_pipeline().save_pretrained(repo)  # a pipeline repo: one folder per component + sculptors_index.json

    # One call: image -> textured mesh.
    pipe = sc.Pipeline.from_pretrained(repo)
    g = torch.Generator("cpu").manual_seed(0)
    mesh = pipe(image=image, num_inference_steps=8, generator=g, texture_size=256).meshes[0]
    print("one call:        ", mesh)

    # By hand, one pipeline per task: image-to-3d -> mesh-to-mesh -> mesh-texturing, sharing the image encoder.
    shape_pipe = SparseFlowShapePipeline.from_pretrained(repo)
    tex_pipe = SparseFlowTexturePipeline.from_pretrained(repo, image_encoder=shape_pipe.image_encoder)
    retopo = sc.ClassicalRetopologyPipeline()
    g = torch.Generator("cpu").manual_seed(0)
    shape = shape_pipe(image=image, num_inference_steps=8, generator=g).meshes[0]
    clean = retopo(mesh=shape, face_count=1000, remesh=True, resolution=96).meshes[0]
    mesh = tex_pipe(mesh=clean, image=image, num_inference_steps=8, generator=g, texture_size=256).meshes[0]
    print("combined by hand:", mesh)

    # The same flow as a ready-made composite pipeline.
    clean_pipe = sc.ImageToCleanAssetPipeline(shape_pipe, retopo, tex_pipe)
    g = torch.Generator().manual_seed(0)
    mesh = clean_pipe(image=image, face_count=1000, base_kwargs={"num_inference_steps": 8, "generator": g},
                      retopology_kwargs={"remesh": True, "resolution": 96},
                      texture_kwargs={"num_inference_steps": 8, "generator": g, "texture_size": 256}).meshes[0]
    print("ready-made:      ", mesh)
    print("wrote", sc.export_to_glb(mesh, "sparseflow_random.glb"))
