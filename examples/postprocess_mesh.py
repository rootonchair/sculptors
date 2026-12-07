"""Reduce any mesh towards a face budget with the mesh processor, and report how close the result stays.

    python examples/postprocess_mesh.py scan.stl --faces 6000 --out scan_low.glb
"""

import argparse

import sculptors as sc
from sculptors.eval import evaluate_mesh

p = argparse.ArgumentParser()
p.add_argument("mesh")
p.add_argument("--faces", type=int, default=6000)
p.add_argument("--out", default="retopo.glb")
p.add_argument("--remesh", action="store_true", help="always remesh through an SDF first")
p.add_argument("--hard-budget", action="store_true")
args = p.parse_args()

mesh = sc.load_mesh(args.mesh)
clean, reports = sc.MeshProcessor().postprocess(mesh, face_count=args.faces, remesh=True if args.remesh else "auto",
                                                hard_budget=args.hard_budget, return_reports=True)
print(f"{mesh.num_faces} -> {reports[0]['face_count']} faces (target {args.faces})")

# Metrics in unit-cube units, so they compare across meshes.
normalized, tf = sc.geom.normalize_to_unit_cube(mesh)
for key, value in evaluate_mesh(tf.apply(clean), normalized, target_face_count=args.faces).items():
    print(f"  {key:<24} {value:.6g}" if isinstance(value, float) else f"  {key:<24} {value}")
print("wrote", sc.export_to_glb(clean, args.out))
