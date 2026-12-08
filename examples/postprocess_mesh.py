"""Reduce any mesh towards a face budget with the geometry functions, and report how close the result stays.

    python examples/postprocess_mesh.py scan.stl --faces 6000 --out scan_low.glb

A mesh with open or non-manifold edges cannot always be collapsed down to the budget: ``--remesh`` rebuilds it
closed first, which also thickens thin sheets by about a grid cell.
"""

import argparse

import sculptors as sc
from sculptors.eval import evaluate_mesh

p = argparse.ArgumentParser()
p.add_argument("mesh")
p.add_argument("--faces", type=int, default=6000)
p.add_argument("--out", default="retopo.glb")
p.add_argument("--remesh", action="store_true", help="rebuild the mesh closed through a signed distance field first")
p.add_argument("--hard-budget", action="store_true")
args = p.parse_args()

mesh = sc.load_mesh(args.mesh)
print("input:", sc.geom.topology_report(mesh))
clean = sc.geom.watertight(mesh) if args.remesh else mesh
clean = sc.geom.decimate(clean, args.faces, hard_budget=args.hard_budget)
print(f"{mesh.num_faces} -> {clean.num_faces} faces (target {args.faces})")
print("result:", sc.geom.topology_report(clean))

# Metrics in unit-cube units, so they compare across meshes.
normalized, tf = sc.geom.normalize_to_unit_cube(mesh)
for key, value in evaluate_mesh(tf.apply(clean), normalized, target_face_count=args.faces).items():
    print(f"  {key:<24} {value:.6g}" if isinstance(value, float) else f"  {key:<24} {value}")
print("wrote", sc.export_to_glb(clean, args.out))
