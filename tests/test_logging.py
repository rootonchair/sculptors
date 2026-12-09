"""Logging and progress bars, as in diffusers: one library logger, verbosity controls, a bar per sampling."""

import io
import logging as stdlib_logging
import os
import subprocess
import sys

import pytest
import torch

import sculptors as sc
import sculptors.testing as st
from sculptors.utils import logging

STEPS = dict(num_inference_steps=3, output_type="latent")


@pytest.fixture(scope="module")
def pipe():
    return st.tiny_trellis_text_pipeline()


def test_one_library_logger_with_verbosity_controls():
    logger = logging.get_logger("sculptors.somewhere")
    assert logging.get_logger().name == "sculptors" and logger.parent is logging.get_logger() and sc.logging is logging
    assert not logging.get_logger().propagate and type(logging.get_logger().handlers[0].formatter).__name__ == "_Formatter"
    previous = logging.get_verbosity()
    try:
        for setter, level in ((logging.set_verbosity_debug, logging.DEBUG), (logging.set_verbosity_info, logging.INFO),
                              (logging.set_verbosity_error, logging.ERROR), (logging.set_verbosity_warning, logging.WARNING)):
            setter()
            assert logging.get_verbosity() == level and logger.isEnabledFor(level) and not logger.isEnabledFor(level - 1)
        assert previous == logging.WARNING, "warnings and errors are shown by default"
    finally:
        logging.set_verbosity(previous)


def test_verbosity_from_the_environment():
    code = "from sculptors.utils import logging; print(logging.get_verbosity())"
    run = lambda value: subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,  # noqa: E731
                                       env={**os.environ, "SCULPTORS_VERBOSITY": value}).stdout.strip()
    assert run("info") == str(logging.INFO) and run("error") == str(logging.ERROR)
    assert run("nonsense") == str(logging.WARNING)


def test_messages_are_plain_for_warnings_and_named_for_notes():
    stream = io.StringIO()
    handler = stdlib_logging.StreamHandler(stream)
    handler.setFormatter(logging.get_logger().handlers[0].formatter)
    logger = logging.get_logger("sculptors.somewhere")
    logging.get_logger().addHandler(handler)
    previous = logging.get_verbosity()
    try:
        logging.set_verbosity_info()
        logger.warning("Something is off.")
        logger.info("structure: 12 occupied voxels")
    finally:
        logging.set_verbosity(previous)
        logging.get_logger().removeHandler(handler)
    assert stream.getvalue().splitlines() == ["Something is off.", "[sculptors] structure: 12 occupied voxels"]


def test_every_sampling_has_a_progress_bar_named_after_its_stage(pipe, capfd):
    pipe(prompt="a chair", **STEPS)
    err = capfd.readouterr().err
    assert "structure: 100%" in err and "latent: 100%" in err and "3/3" in err
    # per pipeline
    try:
        pipe.set_progress_bar_config(disable=True)
        pipe(prompt="a chair", **STEPS)
        assert capfd.readouterr().err == ""
        pipe.set_progress_bar_config(leave=False)
        for bar, desc, total in ((pipe.progress_bar(range(2), desc="shape"), "shape", 2), (pipe.progress_bar(total=4), "", 4)):
            assert bar.desc.rstrip(": ") == desc and bar.total == total and bar.leave is False  # the pipeline's configuration applies
            bar.close()
        with pytest.raises(ValueError, match="iterable or a total"):
            pipe.progress_bar()
    finally:
        pipe.set_progress_bar_config()
    capfd.readouterr()
    # for the whole library
    assert logging.is_progress_bar_enabled()
    logging.disable_progress_bar()
    try:
        pipe(prompt="a chair", **STEPS)
        assert capfd.readouterr().err == "" and pipe.progress_bar(range(2)).disable
    finally:
        logging.enable_progress_bar()
    import inspect

    sampling = [cls for cls in vars(sc).values() if isinstance(cls, type) and issubclass(cls, sc.Pipeline)
                and "__call__" in vars(cls) and getattr(cls, "stages", None)]
    assert len(sampling) >= 9
    for cls in sampling:  # every pipeline with samplings shows them
        assert "self.progress_bar(" in inspect.getsource(cls), cls.__name__


def test_loading_shows_a_bar_over_the_components(pipe, tmp_path, capfd):
    pipe.save_pretrained(tmp_path)
    capfd.readouterr()
    sc.Pipeline.from_pretrained(tmp_path)
    assert "Loading pipeline components: 100%" in capfd.readouterr().err
    logging.disable_progress_bar()
    try:
        sc.Pipeline.from_pretrained(tmp_path)
        assert capfd.readouterr().err == ""
    finally:
        logging.enable_progress_bar()


def test_a_prompt_that_is_cut_is_reported(pipe):
    with st.CaptureLogger() as logs:
        pipe.encode_prompt("a chair")
    assert logs.out == ""
    long = " ".join(f"word{i}" for i in range(12))  # the stand-in tokenizer holds 8 tokens
    with st.CaptureLogger() as logs:
        tokens = pipe.encode_prompt(long)
    assert tokens.shape[1] == 8 and "was truncated" in logs.out and "up to 8 tokens" in logs.out
    assert logs.out.count("<") == 5  # the 12 words less the 7 that fit before the end token


def test_notes_on_stages_and_export_appear_at_the_info_level(pipe):
    pipe.set_progress_bar_config(disable=True)
    try:
        with st.CaptureLogger() as quiet:
            pipe(prompt="a chair", num_inference_steps=2, texture_size=32, face_count=300, generator=torch.Generator().manual_seed(0))
        with st.CaptureLogger(logging.INFO) as notes:
            pipe(prompt="a chair", num_inference_steps=2, texture_size=32, face_count=300, generator=torch.Generator().manual_seed(0))
    finally:
        pipe.set_progress_bar_config()
    assert quiet.out == ""
    lines = notes.out.splitlines()
    assert lines[0].startswith("structure: ") and "occupied voxels on a 8^3 grid" in lines[0]
    assert lines[1].startswith("decode, raw mesh of ") and lines[1].endswith(" s)")
    assert [line.split(",")[0].split(" (")[0] for line in lines[2:]] == ["postprocess: simplify", "postprocess: unwrap",
                                                                        "postprocess: bake a 32 px texture"]
    assert logging.get_verbosity() == logging.WARNING  # restored
