"""Walk the whole API with a tiny randomly-initialised SparseFlow pipeline.

The weights are random, so the asset is noise-shaped: this shows the plumbing
(save, load, stage pipelines sharing a component, retopology, export), not quality.

    python examples/sparseflow_random_weights.py
"""

import tempfile

import numpy as np
import PIL.Image
import torch

import sculptors as sc
from sculptors.testing import tiny_sparseflow_pipeline

image = PIL.Image.fromarray((np.random.RandomState(0).rand(96, 96, 3) * 255).astype(np.uint8))

with tempfile.TemporaryDirectory() as repo:
    tiny_sparseflow_pipeline().save_pretrained(repo)  # a pipeline repo: one folder per component + sculptors_index.json

    # One call: image -> textured asset.
    pipe = sc.Pipeline.from_pretrained(repo)
    g = torch.Generator("cpu").manual_seed(0)
    asset = pipe(image=image, num_inference_steps=8, generator=g, texture_size=256).assets[0]
    print("one call:        ", asset)

    # By hand: shape -> retopology -> texture, sharing the image encoder.
    shape_pipe = sc.SparseFlowShapePipeline.from_pretrained(repo)
    tex_pipe = sc.SparseFlowTexturePipeline.from_pretrained(repo, image_encoder=shape_pipe.image_encoder)
    retopo = sc.ClassicalRetopologyPipeline()
    g = torch.Generator("cpu").manual_seed(0)
    shape = shape_pipe(image=image, num_inference_steps=8, generator=g).meshes[0]
    clean = retopo(mesh=shape, face_count=1000, remesh=True, resolution=96).meshes[0]
    asset = tex_pipe(mesh=clean, image=image, num_inference_steps=8, generator=g, texture_size=256).assets[0]
    print("combined by hand:", asset)

    # The same flow as a ready-made pipeline.
    clean_pipe = sc.ImageToCleanAssetPipeline.from_pretrained(repo, retopology=retopo)
    asset = clean_pipe(image=image, face_count=1000, num_inference_steps=8, generator=torch.Generator().manual_seed(0),
                       texture_size=256, retopology_kwargs={"remesh": True, "resolution": 96}).assets[0]
    print("ready-made:      ", asset)
    print("wrote", sc.export_to_glb(asset, "sparseflow_random.glb"))
