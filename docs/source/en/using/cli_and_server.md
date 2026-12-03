# Command line and server

sculptors installs one command, `sculptors`, with two subcommands.

## sculptors env

Prints what the library found on the machine. Include its output when you report a problem.

```bash
sculptors env
```

```
sculptors 0.1.0.dev0
python 3.13.12 on Darwin arm64
torch 2.13.0 (accelerator: mps)
sparse backends: ['reference'] (active: auto)
optional: meshoptimizer=False xatlas=False trimesh=False scikit-image=True
```

## sculptors serve

Serves one pipeline over HTTP. It is meant for evaluation and for tools that cannot import Python: one process, one pipeline, one request at a time. It uses the standard library only.

```bash
sculptors serve VAST-AI/TripoSG --device cuda --dtype float16 --port 8000
sculptors serve classical-retopology
```

| Option | Meaning |
|---|---|
| `repo` | A repository id or a local pipeline folder, or `classical-retopology` for the pipeline without weights |
| `--host` | The address to listen on. Defaults to `127.0.0.1` |
| `--port` | Defaults to 8000 |
| `--device` | The device to move the pipeline to |
| `--dtype` | `float32`, `float16` or `bfloat16` |
| `--offload` | Use model offloading in place of moving the pipeline to the device |

The server has no code for any particular model. It reads the signature of the loaded pipeline to know what it takes, calls it, and encodes `meshes`.

### Endpoints

| Method and path | Returns |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /v1/pipeline` | The pipeline class, its inputs (`image`, `mesh`), the parameters it accepts with their defaults, and the output formats |
| `POST /v1/generate` | The results of one call |

### A request

```json
{
  "inputs": {"image": "<base64 or a data: URL>"},
  "parameters": {"num_inference_steps": 30, "face_count": 20000},
  "seed": 0,
  "output_format": "glb"
}
```

- `inputs` holds the task's inputs: `image` for an image-to-3D pipeline, `mesh` (with `mesh_format`, `glb` by default) for a mesh-to-mesh pipeline.
- `parameters` are keyword arguments of the pipeline call. Only arguments with a number, string or boolean default can be set; an unknown name is rejected with the list of accepted ones.
- `seed` becomes a CPU generator.
- `output_format` is `glb`, `obj` or `ply`.

### A response

One entry per mesh, with the file in base64, its counts, and the time the call took in seconds:

```json
{
  "outputs": [{"format": "glb", "data": "<base64>", "num_vertices": ..., "num_faces": ...}],
  "pipeline": "TripoSGPipeline",
  "elapsed": ...
}
```

### From Python

```py
import base64
import json
import urllib.request

body = {"inputs": {"image": base64.b64encode(open("cutout.png", "rb").read()).decode()}, "seed": 0}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
)
result = json.load(urllib.request.urlopen(request))
open("object.glb", "wb").write(base64.b64decode(result["outputs"][0]["data"]))
```

> [!WARNING]
> Files travel inline in the request and the response. The server does not read paths or fetch URLs named in a request, has no authentication, and listens on localhost unless told otherwise. Do not expose it to a network you do not trust.

The server is tested with the pipeline without weights and with the dummy pipelines of the test suite. It has not been run with TRELLIS.2 or Pixal3D.

## Serve from Python

```py
import sculptors as sc
from sculptors.serve import serve

pipe = sc.Pipeline.from_pretrained("VAST-AI/TripoSG").to("cuda")
serve(pipe, host="127.0.0.1", port=8000)
```
