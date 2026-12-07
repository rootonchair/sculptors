# Documentation

The pages under `source/en` are written for [hf-doc-builder](https://github.com/huggingface/doc-builder), the tool that builds the 🤗 Diffusers and Transformers documentation, and are organised the way theirs are.

| Folder | Holds |
|---|---|
| `source/en/` | Get started: `index`, `installation`, `quicktour` |
| `source/en/using/` | Task guides: loading, image-to-3D, controlling generation, reproducibility, callbacks, export, meshes |
| `source/en/optimization/` | Memory, speed and precision, devices |
| `source/en/conceptual/` | Philosophy, the task contract, how models are verified, how to add a model |
| `source/en/api/` | Reference: one page per pipeline and per model, and the main classes |

`_toctree.yml` is the table of contents. In the reference pages, `[[autodoc]]` lines pull the API from the docstrings in the code, so the reference is only as good as the docstrings: write them in the `Args:` / `Returns:` / `Examples:` format used throughout the library.

## Build

```bash
pip install hf-doc-builder
doc-builder build sculptors docs/source/en --build_dir build_docs --clean \
    --repo_owner <github owner> --version_tag_suffix ""
```

The build does not stop on a name it cannot find: it leaves the reference in brackets. After a build, search the output for them; the command below should print nothing.

```bash
grep -rhoE '\[`~?[A-Za-z_\.]+`\]([^(]|$)' build_docs | sort | uniq -c
```

## Read it as a site

The build above writes pages for huggingface.co, which supplies the navigation and the stylesheet; opened anywhere else they are bare. To read the documentation locally, or to host it yourself, build the styled site:

```bash
python docs/build_html.py --serve        # builds into build_docs_html, serves http://127.0.0.1:8000
```

It needs Node.js 20 or later and git, and fetches doc-builder at a pinned commit. The layout, with the sidebar, the page outline, dark mode and the syntax colours, is in `docs/site`. Add `?theme=light` or `?theme=dark` to a page address to force a theme.

The pages also read as plain Markdown on GitHub. There the `[[autodoc]]` lines show as they are; the reference they stand for is the docstring of the named class or function.

## Conventions

- A pipeline page states the paper with its authors and abstract, the facts of the port in a table, usage, what differs from the original, and the measurements with their conditions.
- A figure in the documentation is a measurement. State the device and the precision, and say when a comparison was made by eye.
- State what was not checked.
- Code examples use `py` fences. Examples that need weights cannot be run in the test suite; keep them minimal and re-run them when the API changes.

## Adding a model

One page under `source/en/api/pipelines`, one per new model class under `source/en/api/models`, an entry for each in `_toctree.yml`, and a row in the table of supported models in `index.md`.
