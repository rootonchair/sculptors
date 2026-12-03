# Documentation

The pages under `source/en` are written for [hf-doc-builder](https://github.com/huggingface/doc-builder), the tool that builds the 🤗 Diffusers and Transformers documentation. `_toctree.yml` is the table of contents; `[[autodoc]]` lines pull the API reference from the docstrings in the code.

```bash
pip install hf-doc-builder
doc-builder build sculptors docs/source/en --build_dir build_docs --clean     # checks every reference resolves
doc-builder preview sculptors docs/source/en                                  # a local site; needs Node.js
```

The pages also read as plain Markdown on GitHub, where the `[[autodoc]]` lines show as they are: the reference they stand for is the docstring of the named class.

When adding a model: one page under `source/en/api/pipelines`, one per new model class under `source/en/api/models`, and an entry for each in `_toctree.yml`.
