"""The guide's API reference against the SDK."""
import ast
import inspect
import re
from pathlib import Path

import nextron_cloud
from nextron_cloud import NexTron, data, experiments
from nextron_cloud.live import LiveRun

API = Path(__file__).parents[1] / "skills/nextron-cloud/references/api.md"
RESOURCES = ("datasets", "jobs", "checkpoints", "rl", "inference", "support")


def test_api_reference_matches_the_signatures():
    """Each call in the first column names the SDK's arguments, in order, with their defaults and the `*`; and every
    public method of the client's resources has a row."""
    client = NexTron(api_key="test", base_url="http://127.0.0.1:1")
    roots = {"client": client, "live": LiveRun, "data": data, "experiments": experiments, "chat": client.chat,
             **{name: getattr(client, name) for name in RESOURCES}}
    kinds = inspect.Parameter
    listed, wrong = set(), []
    for row in re.findall(r"^\| (`.*?) \| ", API.read_text(encoding="utf-8"), re.M):
        for name, args in re.findall(r"`([a-z_][\w.]*)\(([^`]*)\)`", row):
            first, *rest = name.split(".")
            call = roots[first] if rest else getattr(nextron_cloud, first)
            for part in rest:
                call = getattr(call, part)
            real = [p for p in inspect.signature(call).parameters.values() if p.name != "self"]
            written = ast.parse(f"def f({args}): pass").body[0].args
            defaults = [kinds.empty] * (len(written.args) - len(written.defaults)) + [ast.literal_eval(d) for d in written.defaults]
            defaults += [kinds.empty if d is None else ast.literal_eval(d) for d in written.kw_defaults]
            says = list(zip([a.arg for a in written.args + written.kwonlyargs], defaults))
            has = [(p.name, p.default) for p in real if p.kind is not kinds.VAR_KEYWORD]
            keywords = [p.name for p in real if p.kind is kinds.KEYWORD_ONLY]
            if says != has or [a.arg for a in written.kwonlyargs] != keywords or bool(written.kwarg) != (real[-1:] != [] and real[-1].kind is kinds.VAR_KEYWORD):
                wrong.append(f"{name}({args}): the SDK has {inspect.signature(call)}")
            listed.add(name)
    assert not wrong, "\n".join(wrong)
    public = {f"{name}.{method}" for name in (*RESOURCES, "live") for method, _ in
              inspect.getmembers(roots[name] if name == "live" else type(roots[name]), callable) if not method.startswith("_")}
    assert public <= listed, f"api.md has no row for {sorted(public - listed)}"
