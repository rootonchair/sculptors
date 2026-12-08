# Geometry

`sculptors.geom` holds the mesh operations the pipelines are built on: surface extraction, simplification, repair and UV unwrapping. They take and return [`Mesh`], are written in PyTorch, NumPy and SciPy, and can be used on their own. [Working with meshes](../using/mesh_processing) is the guide to them.

```py
import sculptors as sc

closed = sc.geom.watertight(sc.load_mesh("scan.obj"))
low = sc.geom.decimate(closed, face_count=10_000)
print(sc.geom.topology_report(low))
```

## Simplification

[[autodoc]] geom.decimate

[[autodoc]] geom.cluster_decimate

[[autodoc]] geom.build_lods

## Repair and inspection

[[autodoc]] geom.watertight

[[autodoc]] geom.topology_report

[[autodoc]] geom.is_watertight

[[autodoc]] geom.connected_components

[[autodoc]] geom.fill_holes

[[autodoc]] geom.remove_small_components

[[autodoc]] geom.merge_vertices

## UV unwrapping

[[autodoc]] geom.uv_unwrap

## Surface extraction

[[autodoc]] geom.extract_surface

[[autodoc]] geom.sparse_flexicubes_to_mesh

[[autodoc]] geom.split_features

[[autodoc]] geom.sample_field

## Voxelization

[[autodoc]] geom.voxelize_surface
