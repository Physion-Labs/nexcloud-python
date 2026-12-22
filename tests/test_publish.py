import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Publish runs on Ubuntu")
def test_publish_artifact(tmp_path):
    workflow = (Path(__file__).parents[1] / ".github/workflows/publish.yml").read_text()
    build, publish = workflow.split("\n  publish:")
    before, after = build.split("actions/upload-artifact@")
    assert before.index("uv build") < before.index("assert tops") < before.index("id: freeze")
    assert all(command in after for command in ("uv sync", "mypy", "pytest"))
    assert "needs: build" in publish
    assert publish.index("actions/download-artifact@") < publish.index("needs.build.outputs.sums") < publish.index("pypa/")

    def run(section, **env):
        script = dedent(section.split("run: |\n", 1)[1].split("\n      - ", 1)[0])
        return subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=tmp_path, env={**os.environ, **env})

    output = tmp_path.parent / f"{tmp_path.name}.out"
    wheel = tmp_path / "pkg-1-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    (tmp_path / "pkg-1.tar.gz").write_bytes(b"source")
    assert run(before.split("id: freeze")[1], GITHUB_OUTPUT=str(output)).returncode == 0
    expected = "\n".join(output.read_text().splitlines()[1:-1])
    manifest = tmp_path / "SHA256SUMS"
    verify = publish.split("needs.build.outputs.sums")[1]
    assert run(verify, EXPECTED=expected).returncode == 0
    assert not manifest.exists()
    manifest.write_text("changed")
    assert run(verify, EXPECTED=expected).returncode != 0
    manifest.write_text(expected + "\n")
    wheel.write_bytes(b"changed")
    assert run(verify, EXPECTED=expected).returncode != 0
