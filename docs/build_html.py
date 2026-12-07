"""Build the documentation as a self-contained, styled HTML site, and optionally serve it.

``doc-builder build --html`` renders pages for huggingface.co, which supplies the navigation and the stylesheet:
opened anywhere else they are bare. This script builds with the same tool and the layout in ``docs/site``, which
carries its own sidebar, page outline, dark mode and syntax colours.

    pip install hf-doc-builder          # for its Python dependencies; Node.js >= 20 and git are needed too
    python docs/build_html.py --serve   # builds into build_docs_html and serves http://127.0.0.1:8000

The site is built for the base path ``/docs/sculptors/main/en``, the one doc-builder writes into the links between
pages. To host it, publish the output folder under ``/docs``.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
DOC_BUILDER_URL = "https://github.com/huggingface/doc-builder"
DOC_BUILDER_COMMIT = "d26805e"  # the layout in docs/site is written against the kit of this commit
BASE = "/docs/sculptors/main/en"


def prepare_doc_builder(folder: Path) -> Path:
    """Clone doc-builder at the pinned commit into ``folder`` and put the site layout into its kit."""
    if not (folder / "kit").is_dir():
        subprocess.run(["git", "clone", "--quiet", DOC_BUILDER_URL, str(folder)], check=True)
    subprocess.run(["git", "-C", str(folder), "checkout", "--quiet", "--force", DOC_BUILDER_COMMIT], check=True)
    kit, site = folder / "kit", DOCS / "site"
    shutil.copy(site / "+layout.svelte", kit / "src" / "routes" / "+layout.svelte")
    shutil.copy(site / "+layout.ts", kit / "src" / "routes" / "+layout.ts")
    shutil.copy(site / "MermaidChart.svelte", kit / "src" / "lib" / "MermaidChart.svelte")
    with open(kit / "src" / "app.css", "a", encoding="utf-8") as f:
        f.write((site / "site.css").read_text(encoding="utf-8"))
    toc = yaml.safe_load((DOCS / "source" / "en" / "_toctree.yml").read_text(encoding="utf-8"))
    (kit / "src" / "lib" / "toc.json").write_text(json.dumps(toc), encoding="utf-8")
    # The stock build turns every stylesheet link into a preload, because huggingface.co brings the styles.
    postbuild = kit / "postbuild.sh"
    lines = [line for line in postbuild.read_text(encoding="utf-8").splitlines() if 'rel="stylesheet"' not in line]
    postbuild.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # For the same reason it empties the generated CSS.
    postcss = kit / "postcss.config.cjs"
    config = postcss.read_text(encoding="utf-8")
    if 'process.argv.includes("build")' not in config:
        raise RuntimeError("postcss.config.cjs is not the one docs/site was written against")
    postcss.write_text(config.replace('process.argv.includes("build")', "false"), encoding="utf-8")
    return folder


def build(out: Path, doc_builder: Path, repo_owner: str) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(doc_builder / "src"), env.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, "-m", "doc_builder.commands.doc_builder_cli", "build", "sculptors", str(DOCS / "source" / "en"),
         "--build_dir", str(out), "--clean", "--html", "--repo_owner", repo_owner],
        check=True, cwd=REPO, env=env)


def serve(out: Path, port: int) -> None:
    """Serve ``out`` under /docs, resolving page links, which carry no ``.html``."""

    class Handler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            path = path.split("?")[0].split("#")[0]
            full = out / path.removeprefix("/docs").lstrip("/")
            if full.is_dir():
                return str(full / "index.html")
            if not full.exists() and full.with_name(full.name + ".html").exists():
                return str(full.with_name(full.name + ".html"))
            return str(full)

        def do_GET(self):
            if self.path in ("/", "/docs", "/docs/"):
                self.send_response(302)
                self.send_header("Location", BASE + "/")
                self.end_headers()
            else:
                super().do_GET()

        def log_message(self, *args):
            pass

    print(f"serving http://127.0.0.1:{port}{BASE}/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "build_docs_html", help="output folder")
    parser.add_argument("--doc-builder", type=Path, default=None,
                        help="where the doc-builder checkout is kept; defaults to <out>.doc-builder")
    parser.add_argument("--repo-owner", default="sculptors-community", help="GitHub owner used in the source links")
    parser.add_argument("--serve", nargs="?", type=int, const=8000, default=None, metavar="PORT",
                        help="serve the site after building (default port 8000)")
    parser.add_argument("--no-build", action="store_true", help="only serve an existing build")
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.no_build:
        doc_builder = (args.doc_builder or out.with_name(out.name + ".doc-builder")).resolve()
        build(out, prepare_doc_builder(doc_builder), args.repo_owner)
        print(f"built {out}")
    if args.serve is not None:
        serve(out, args.serve)


if __name__ == "__main__":
    main()
