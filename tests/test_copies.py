"""Code shared between pipelines is copied, not inherited, as in diffusers. A copy is marked

    # Copied from sculptors.pipelines.trellis2.pipeline_trellis2.Trellis2Pipeline.sample_shape with Old->New, Other->New

on the line above the function or class (above its decorators). This test fails when a copy differs from its
source after the replacements.
"""

import ast
import importlib
import inspect
import pathlib
import re
import textwrap

import pytest

SRC = pathlib.Path(__file__).parent.parent / "src" / "sculptors"
MARK = re.compile(r"^\s*# Copied from (sculptors[\w.]*)(?: with (.+))?$")


def resolve(path: str):
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = inspect.getattr_static(obj, name)
        return obj.__func__ if isinstance(obj, (staticmethod, classmethod)) else obj
    raise ImportError(path)


def copies():
    found = []
    for file in sorted(SRC.rglob("*.py")):
        lines = file.read_text().splitlines()
        starts = {min([node.lineno] + [d.lineno for d in node.decorator_list]): node for node in ast.walk(ast.parse("\n".join(lines)))
                  if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for number, line in enumerate(lines, 1):
            match = MARK.match(line)
            if match:
                node = starts.get(number + 1)
                assert node is not None, f"{file}:{number}: no function or class follows the comment"
                copy = textwrap.dedent("\n".join(lines[number:node.end_lineno]))
                found.append(pytest.param(match[1], match[2], copy, id=f"{file.stem}:{node.name}"))
    return found


def test_there_are_copies_to_check():
    assert len(copies()) >= 10


@pytest.mark.parametrize("source, replacements, copy", copies())
def test_a_copy_is_identical_to_its_source(source, replacements, copy):
    original = textwrap.dedent(inspect.getsource(resolve(source))).rstrip("\n")
    for pair in (replacements or "").split(","):
        if pair.strip():
            old, new = pair.strip().split("->")
            original = original.replace(old, new)
    assert copy == original, f"the copy differs from {source}: update one of the two"
