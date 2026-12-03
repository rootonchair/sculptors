"""``sculptors serve``: one HTTP API for every pipeline.

Meant for evaluation, add-ons and moderate load: one process, one pipeline,
requests run one at a time. Standard library only.

    GET  /health            -> {"status": "ok"}
    GET  /v1/pipeline       -> pipeline class, accepted inputs and parameters
    POST /v1/generate       -> run the pipeline

Request body (JSON)::

    {
      "inputs": {"image": "<base64 or data: URL>", "mesh": "<base64>", "mesh_format": "glb"},
      "parameters": {"num_inference_steps": 25, "face_count": 4000},
      "seed": 0,
      "output_format": "glb"            # glb | obj | ply
    }

Response::

    {"outputs": [{"format": "glb", "data": "<base64>", "num_vertices": 0, "num_faces": 0}], "pipeline": "...", "elapsed": 1.2}

Files are passed inline; the server never reads paths or fetches URLs named in a request.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple

import PIL.Image
import torch

from ..utils.mesh import Asset, Mesh
from ..pipelines.pipeline_utils import Pipeline
from ..utils.export import export_to_glb, export_to_obj, export_to_ply
from ..utils.loading import _LOADERS

RESERVED = {"self", "image", "mesh", "generator", "latents", "return_dict", "output_type", "callback_on_step_end"}
MAX_BODY = 256 * 1024 * 1024


class RequestError(ValueError):
    pass


def _b64(data: str) -> bytes:
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        return base64.b64decode(data, validate=True)
    except Exception as e:
        raise RequestError("file fields must be base64 or a data: URL") from e


def describe(pipe: Pipeline) -> Dict[str, Any]:
    params = inspect.signature(pipe.__call__).parameters
    return {
        "pipeline": type(pipe).__name__,
        "inputs": [n for n in ("image", "mesh") if n in params],
        "parameters": {n: (None if p.default is inspect.Parameter.empty else p.default)
                       for n, p in params.items() if n not in RESERVED and isinstance(p.default, (int, float, str, bool, type(None)))},
        "output_formats": ["glb", "obj", "ply"],
    }


def _encode(obj, fmt: str) -> Dict[str, Any]:
    mesh = obj.mesh if isinstance(obj, Asset) else obj
    if fmt == "glb":
        data = export_to_glb(obj)
    elif fmt in ("obj", "ply"):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"out.{fmt}")
            (export_to_obj if fmt == "obj" else export_to_ply)(mesh, path)
            with open(path, "rb") as f:
                data = f.read()
    else:
        raise RequestError(f"unknown output_format {fmt!r}")
    return {"format": fmt, "data": base64.b64encode(data).decode(), "num_vertices": mesh.num_vertices, "num_faces": mesh.num_faces}


def run_request(pipe: Pipeline, body: Dict[str, Any]) -> Dict[str, Any]:
    """Validate one request body, call the pipeline, encode the results. Raises RequestError on bad input."""
    info = describe(pipe)
    inputs = body.get("inputs") or {}
    kwargs: Dict[str, Any] = {}
    for name in info["inputs"]:
        if name not in inputs:
            raise RequestError(f"this pipeline needs inputs.{name}")
    if "image" in info["inputs"]:
        try:
            image = PIL.Image.open(io.BytesIO(_b64(inputs["image"])))
            image.load()
        except RequestError:
            raise
        except Exception as e:
            raise RequestError("inputs.image is not a readable image") from e
        kwargs["image"] = image
    if "mesh" in info["inputs"]:
        ext = "." + str(inputs.get("mesh_format", "glb")).lower().lstrip(".")
        if ext not in _LOADERS:
            raise RequestError(f"mesh_format must be one of {sorted(e[1:] for e in _LOADERS)}")
        try:
            kwargs["mesh"] = _LOADERS[ext](_b64(inputs["mesh"]))
        except RequestError:
            raise
        except Exception as e:
            raise RequestError("inputs.mesh could not be parsed") from e
    params = body.get("parameters") or {}
    unknown = set(params) - set(info["parameters"])
    if unknown:
        raise RequestError(f"unknown parameters {sorted(unknown)}; accepted: {sorted(info['parameters'])}")
    kwargs.update(params)
    signature = inspect.signature(pipe.__call__).parameters
    if "generator" in signature and body.get("seed") is not None:
        kwargs["generator"] = torch.Generator("cpu").manual_seed(int(body["seed"]))
    fmt = str(body.get("output_format", "glb")).lower()
    if fmt not in info["output_formats"]:
        raise RequestError(f"unknown output_format {fmt!r}")
    if "asset" in getattr(pipe, "output_types", ()):  # the export-ready result, not a raw intermediate mesh
        kwargs["output_type"] = "asset"
    start = time.time()
    results = pipe(**kwargs).to_tuple()[0]
    outputs = [_encode(r, fmt) for r in results if isinstance(r, (Mesh, Asset))]
    return {"outputs": outputs, "pipeline": info["pipeline"], "elapsed": round(time.time() - start, 3)}


def make_server(pipe: Pipeline, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/pipeline":
                self._send(200, describe(pipe))
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/generate":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length <= 0 or length > MAX_BODY:
                    raise RequestError("missing or oversized request body")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise RequestError("request body must be a JSON object")
                with lock:
                    result = run_request(pipe, body)
                self._send(200, result)
            except (RequestError, json.JSONDecodeError) as e:
                self._send(400, {"error": str(e)})
            except Exception as e:  # pipeline failure
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            print(f"[sculptors serve] {self.address_string()} {fmt % args}")

    return ThreadingHTTPServer((host, port), Handler)


def serve(pipe: Pipeline, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = make_server(pipe, host, port)
    print(f"[sculptors serve] {type(pipe).__name__} on http://{host}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
