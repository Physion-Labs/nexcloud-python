"""Exercise the console entry point and public SDK independently on the same MockTransport."""

import hashlib
import json
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import TypeAdapter

from nextron_cloud import APIError, cli, data, experiments, verify
from tests.conftest import body
from tests.test_client import JOB


ORG = dict(id="o", name="team", role="owner")
ACCOUNT = dict(org=ORG, orgs=[ORG], billing={})
MODELS = [dict(id="m", name="Model", maker="maker", params="1B", active_params="1B", architecture="dense",
               input=["text"], methods={}, batch_size=True, validation_set=True, layouts={})]
LAYOUTS = [dict(id="gpu", name="GPU", nodes=1, gpus=1, models=["m"], coming_soon=False, available=True, queued=0)]
DATA = dict(id="d", name="data", state="ready", bytes=1, created=1)
UPLOAD = dict(id="u", model="m", name="weights", state="ready", bytes=1, created=1)
STORAGE = "https://storage.test/file"
FILE = dict(name="model.json", bytes=1, sha256=hashlib.sha256(b"x").hexdigest(), url=STORAGE)
CHECKPOINT = dict(step=1, bytes=1, expires=100, files=[FILE])
EXPORT = dict(id="e", job_id="job_1", state="done", target={}, created=1, updated=2, bytes_total=1, bytes_done=1)
DONE = JOB | dict(state="succeeded", checkpoint={"status": "ready"})
HOLD = dict(credits=3, balance=5, enough=True)
ESTIMATE = dict(metered=True, tokens=1, price_per_mtok=100, **HOLD)
RUN = dict(id="r", state="ready", model="m", params={}, created=1, updated=1)
SAVE = dict(job_id="r", name="s", step=1, with_optimizer=False, state="ready", bytes=1, created=1, files=[FILE])
TICKET = dict(id="t", subject="help", status="open", opened_by="me", created_at=1, updated_at=1)
JOBS = "/training/jobs"
JOB_PATH = JOBS + "/job_1"
RL = "/training/sessions"
HF = "https://huggingface.co/datasets/a/b"
DRAFT = "--model m --dataset d --layout gpu --param max_steps=5 --param train_type=lora"
SETTINGS = dict(model="m", dataset_id="d", layout="gpu", params=dict(max_steps=5, train_type="lora"))
SWEEP = "sweep --name test --model m --dataset d --grid seed=1,2"
GRID = dict(name="test", model="m", dataset_id="d", axes={"seed": [1, 2]})


def case(command, call, *responses, code=0, output="json", marks=()):
    return pytest.param(command, call, responses, code, output, id=command, marks=marks)


def upload(c):
    return c.datasets.wait(c.datasets.upload("train.jsonl", name="data").id)


def import_split(c):
    return c.datasets.wait(c.datasets.import_huggingface(HF, config="en", split="test", name="data").id)


def preview_run(c, group):
    estimate = getattr(c, group).estimate(model="m", max_hours=2)
    c.models()
    label = "RL" if group == "rl" else "inference"
    return dict(created=False, price="billed by time", estimate=estimate.model_dump(include=set(HOLD)),
                next=f"show the cost to the owner; rerun with --yes to start the {label} run")


def preview_sweep(c):
    rows = experiments.sweep(c, **GRID)
    return dict(jobs=rows, total_credits=6, unpriced=[], created=False,
                next="show the total to the owner; rerun with --yes to start every job")


CASES = [
    case("me", lambda c: c.me(), ("GET /me", ACCOUNT)),
    case("models", lambda c: c.models(), ("GET /models", MODELS)),
    case("layouts", lambda c: c.layouts(), ("GET /layouts", LAYOUTS)),
    case("datasets list --sample", lambda c: [d for d in c.datasets.list() if d.sample],
         ("GET /datasets", [DATA, DATA | dict(id="s", sample=True)])),
    case("datasets get d", lambda c: c.datasets.get("d"), ("GET /datasets/d", DATA)),
    case(f"datasets splits {HF}", lambda c: c.datasets.huggingface_splits(HF),
         ("POST /datasets/huggingface/splits", {"splits": [{"split": "test"}]})),
    case("datasets download-url d", lambda c: {"url": c.datasets.download_url("d")},
         ("GET /datasets/d/download", {"url": STORAGE})),
    case("datasets delete d", lambda c: c.datasets.delete("d"), ("DELETE /datasets/d", None)),
    case("checkpoints list", lambda c: c.checkpoints.list(), ("GET /checkpoints", [UPLOAD])),
    case("checkpoints delete u", lambda c: c.checkpoints.delete("u"), ("DELETE /checkpoints/u", None)),
    case("checkpoints upload weights --model m --name custom",
         lambda c: c.checkpoints.upload("weights", model="m", name="custom"),
         ("POST /checkpoints", dict(id="u", part_bytes=100)), ("POST /checkpoints/u/parts", {"urls": [STORAGE]}),
         ("PUT " + STORAGE, None), ("POST /checkpoints/u/complete", UPLOAD)),
    case("jobs estimate " + DRAFT, lambda c: c.jobs.estimate(**SETTINGS), ("POST /training/estimate", ESTIMATE)),
    case("jobs create " + DRAFT, lambda c: dict(estimate=c.jobs.estimate(**SETTINGS), created=False,
         next="show the cost to the owner; rerun with --yes to start the job"), ("POST /training/estimate", ESTIMATE), code=3),
    case("jobs create " + DRAFT + " --yes --tag a --tag b --name demo --idempotency-key abc",
         lambda c: c.jobs.create(**SETTINGS, tags=["a", "b"], name="demo", idempotency_key="abc"),
         ("POST " + JOBS, JOB)),
    case("jobs list --tag a", lambda c: c.jobs.list(tag="a"), ("GET " + JOBS, [JOB, DONE | dict(tags=["a"])])),
    case("jobs get job_1", lambda c: c.jobs.get("job_1"), ("GET " + JOB_PATH, JOB)),
    case("jobs wait job_1", lambda c: c.jobs.wait("job_1"), ("GET " + JOB_PATH, JOB), ("GET " + JOB_PATH, DONE)),
    case("jobs wait-checkpoint job_1", lambda c: c.jobs.wait_checkpoint("job_1"), ("GET " + JOB_PATH, DONE)),
    case("jobs cancel job_1", lambda c: c.jobs.cancel("job_1"), ("POST " + JOB_PATH + "/cancel", JOB)),
    case("jobs resume job_1", lambda c: c.jobs.resume("job_1"),
         ("GET " + JOB_PATH, JOB | dict(state="failed", resumable_step=2)), ("POST " + JOBS, JOB)),
    case("jobs progress job_1", lambda c: c.jobs.progress("job_1"),
         (f"GET {JOB_PATH}/progress", dict(id="job_1", state="queued", phase="queued", last_activity=1, idle_seconds=2))),
    case("jobs billing job_1", lambda c: c.jobs.billing("job_1"),
         (f"GET {JOB_PATH}/billing", dict(job_id="job_1", state="succeeded", billing="settled",
                                          held_credits=2, charged_credits=1, settled_at=2))),
    case("jobs metrics job_1", lambda c: c.jobs.metrics("job_1"),
         (f"GET {JOB_PATH}/metrics", [dict(step=1, total_steps=2, loss=1, ts=1, step_time_s=1,
                                           tokens_per_s_per_gpu=2, tokens_per_s_total=2)])),
    case("jobs events job_1 --after 3", lambda c: list(c.jobs.events("job_1", after=3)),
         (f"GET {JOB_PATH}/events?after=3&limit=5000", dict(events=[dict(seq=4, ts=1, type="start", data={})], next_cursor=4)),
         (f"GET {JOB_PATH}/events?after=4&limit=5000", dict(events=[], next_cursor=4)), output="jsonl"),
    case("jobs logs job_1", lambda c: "".join(line.line + "\n" for line in c.jobs.logs("job_1")),
         (f"GET {JOB_PATH}/logs?cursor=0&limit=5000", dict(lines=[dict(seq=1, ts=1, line="hello")], next_cursor=1)),
         (f"GET {JOB_PATH}/logs?cursor=1&limit=5000", dict(lines=[], next_cursor=1)), output="text"),
    case("jobs serve-rewards job_1 score.py:score", lambda c: dict(batches_scored=c.jobs.serve_rewards("job_1", lambda item: 1)),
         (f"GET {JOB_PATH}/rollouts", dict(batches=[dict(id="b", created=1, prompts={"0": []}, items=[{"row": 0}])])),
         (f"POST {JOB_PATH}/rollouts/b/scores", {}), (f"GET {JOB_PATH}/rollouts", dict(batches=[])), ("GET " + JOB_PATH, DONE)),
    case("jobs checkpoint job_1", lambda c: c.jobs.checkpoint("job_1"), (f"GET {JOB_PATH}/checkpoint", CHECKPOINT)),
    case("jobs delete-checkpoint job_1", lambda c: c.jobs.delete_checkpoint("job_1"), (f"DELETE {JOB_PATH}/checkpoint", None)),
    case("jobs download job_1 out --include *.json",
         lambda c: dict(path=str(c.jobs.download_checkpoint("job_1", "out", include=["*.json"]))),
         (f"GET {JOB_PATH}/checkpoint", CHECKPOINT | dict(files=[FILE, FILE | dict(name="skip.bin")])), ("GET " + STORAGE, b"x")),
    case("jobs export job_1 job.zip", lambda c: dict(path=str(c.jobs.export("job_1", "job.zip"))),
         (f"GET {JOB_PATH}/export", b"zip")),
    case("jobs export-checkpoint job_1 --huggingface a/b --public",
         lambda c: c.jobs.export_checkpoint_huggingface("job_1", "a/b", token="fake-token", private=False),
         (f"POST {JOB_PATH}/exports", EXPORT)),
    case("jobs export-checkpoint job_1 --s3 bucket --prefix test --region us-west-2",
         lambda c: c.jobs.export_checkpoint_s3("job_1", "bucket", access_key_id="fake-id", secret_access_key="fake-key",
                                               prefix="test", region="us-west-2"), (f"POST {JOB_PATH}/exports", EXPORT)),
    case("jobs export-checkpoint job_1 --huggingface a/b --wait",
         lambda c: c.jobs.wait_checkpoint_export("job_1", c.jobs.export_checkpoint_huggingface(
             "job_1", "a/b", token="fake-token").id),
         (f"POST {JOB_PATH}/exports", EXPORT | dict(state="queued")),
         (f"GET {JOB_PATH}/exports", [EXPORT | dict(state="failed")]), code=1),
    case("jobs checkpoint-exports job_1", lambda c: c.jobs.checkpoint_exports("job_1"), (f"GET {JOB_PATH}/exports", [EXPORT])),
    case("jobs wait-checkpoint-export job_1 e", lambda c: c.jobs.wait_checkpoint_export("job_1", "e"),
         (f"GET {JOB_PATH}/exports", [EXPORT])),
    case("rl start --model m --max-hours 2 --yes --max-context 4096 --no-grad-clip --images --lora-rank 8 "
         "--no-train-attn --tag demo --name trial --idle-timeout 120",
         lambda c: c.rl.start(model="m", max_hours=2, max_context=4096, grad_clip=False, images=True, lora_rank=8,
                              train_attn=False, tags=["demo"], name="trial", idle_timeout=120), ("POST " + RL, RUN)),
    case("rl metrics r", lambda c: c.rl.metrics("r"),
         (f"GET {JOBS}/r/metrics", [dict(step=1, ts=1, step_s=2, generation_s=1, train_s=1, client_s=0, session_s=2, replies=1)])),
    case("rl rollouts r --step 2", lambda c: c.rl.rollouts("r", step=2),
         (f"GET {RL}/r/rollouts?step=2", dict(steps=[2], step=2, groups=[]))),
    case("rl saves r", lambda c: c.rl.saves("r"), (f"GET {RL}/r/saves", [SAVE])),
    case("rl saves", lambda c: c.rl.saves(), ("GET /training/saves", [SAVE])),
    case("rl download-save r s out", lambda c: str(c.rl.download_save("r", "s", "out")),
         (f"GET {RL}/r/saves/s", SAVE), ("GET " + STORAGE, b"x")),
    case("rl keep-save r s --ttl-seconds 300", lambda c: c.rl.keep_save("r", "s", ttl_seconds=300),
         (f"PUT {RL}/r/saves/s/ttl", SAVE)),
    case("rl delete-save r s", lambda c: c.rl.delete_save("r", "s"), (f"DELETE {RL}/r/saves/s", None)),
    case("inference start --job job_1 --max-hours 1.5 --yes --images --idle-timeout 90 --name test --tag a",
         lambda c: c.inference.start(job_id="job_1", max_hours=1.5, images=True, idle_timeout=90, name="test", tags=["a"]),
         ("POST /inference", RUN)),
    case("support open --subject help --body question",
         lambda c: c.support.create(subject="help", body="question"), ("POST /support", TICKET)),
    case("support open --subject help --body question --run r",
         lambda c: c.support.create(subject="help", body="question", run_id="r"), ("POST /support", TICKET)),
    case("support list", lambda c: c.support.list(), ("GET /support", [TICKET])),
    case("support get t", lambda c: c.support.get("t"), ("GET /support/t", TICKET)),
    case("support reply t --body thanks", lambda c: c.support.reply("t", "thanks"), ("POST /support/t/messages", TICKET)),
    case("support close t", lambda c: c.support.close("t"), ("POST /support/t/close", None)),
    case(SWEEP, preview_sweep, ("POST /training/estimate", ESTIMATE), ("POST /training/estimate", ESTIMATE), code=3),
    case(SWEEP + " --yes", lambda c: dict(tag=experiments.sweep_tag("test"), jobs=experiments.sweep(c, **GRID, start=True)),
         ("POST " + JOBS, JOB), ("POST " + JOBS, JOB | dict(id="job_2"))),
    case("report --tag a", lambda c: experiments.report(c, tag="a"),
         ("GET " + JOBS, [JOB | dict(tags=["a"])]), ("GET " + JOB_PATH, JOB)),
    case("verify --steps reads --json report.json", lambda c: verify.run(c, ["reads"]),
         ("GET /me", ACCOUNT), ("GET /status", {}), ("GET /models", MODELS), ("GET /layouts", LAYOUTS),
         ("GET /datasets", [DATA]), ("GET " + JOBS, [JOB]), output="verify"),
]

for group, path, stop in [("rl", RL, "close"), ("inference", "/inference", "stop")]:
    CASES.extend([
        case(f"{group} start --model m --max-hours 2", lambda c, g=group: preview_run(c, g),
             (f"POST {path}/estimate", HOLD), ("GET /models", MODELS), code=3),
        case(f"{group} list", lambda c, g=group: getattr(c, g).list(), (f"GET {path}", [RUN])),
        case(f"{group} get r", lambda c, g=group: getattr(c, g).get("r"), (f"GET {path}/r", RUN)),
        case(f"{group} wait r --timeout 20", lambda c, g=group: getattr(c, g).wait("r", timeout=20),
             (f"GET {path}/r", RUN | dict(state="starting")), (f"GET {path}/r", RUN)),
        case(f"{group} stop r --wait", lambda c, g=group: getattr(c, g).stop("r", wait=True),
             (f"POST {path}/r/{stop}", RUN | dict(state="closing")), (f"GET {path}/r", RUN | dict(state="closed"))),
    ])

for state, status in [("ready", 0), ("invalid", 1)]:
    checked = ("GET /datasets/d", DATA | dict(state=state))
    CASES.extend([
        case("datasets upload train.jsonl --name data", upload,
             ("POST /datasets", dict(id="d", part_bytes=1024, part_urls=[STORAGE])), ("PUT " + STORAGE, None),
             ("POST /datasets/d/complete", DATA | dict(state="checking")), checked, code=status),
        case(f"datasets import {HF} --config en --split test --name data", import_split,
             ("POST /datasets/huggingface", DATA | dict(state="checking")), checked, code=status),
    ])


def invoke(command, code, capsys):
    try:
        cli.main(shlex.split(command))
    except SystemExit as exc:
        actual = exc.code
    else:
        actual = 0
    captured = capsys.readouterr()
    assert actual == code, captured
    return captured.out


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("NEXCLOUD_API_KEY", "nk_test")
    monkeypatch.setenv("NEXCLOUD_BASE_URL", "https://api.test")
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    def enter(name):
        root = tmp_path / name
        root.mkdir()
        monkeypatch.chdir(root)
        Path("train.jsonl").write_text('{"prompt":"one","completion":"two"}\n' * 4)
        Path("weights").mkdir()
        Path("weights/model.safetensors").write_bytes(b"x")
        Path("score.py").write_text("def score(item): return 1\n")
    return enter


@pytest.mark.parametrize("failure", [False, True], ids=["success", "api-error"])
@pytest.mark.parametrize("command,call,responses,code,output", CASES)
def test_http_parity(command, call, responses, code, output, failure, workspace, make_client, capsys, monkeypatch):
    requests = []
    if failure:
        responses = responses[:1]
        code = 1

    def handle(request):
        route, payload = responses[len(requests)]
        method, target = route.split()
        url = target if target.startswith("https://") else "https://api.test/v1" + target
        assert (request.method, str(request.url)) == (method, url)
        content = body(request) if request.headers.get("content-type") == "application/json" else request.content
        requests.append((method, str(request.url), content))
        if "--idempotency-key" in command:
            assert request.headers["Idempotency-Key"] == "abc"
        if failure:
            return httpx.Response(403, json={"error": "denied", "detail": "access denied"})
        if isinstance(payload, bytes):
            return httpx.Response(200, content=payload)
        return httpx.Response(200, json=payload)

    workspace("sdk")
    with make_client(handle) as client:
        if output == "verify":
            monkeypatch.setattr(verify, "time", SimpleNamespace(monotonic=lambda: 1.0))
            expected = call(client)
            assert expected["ok"] is not failure
            if failure:
                assert expected["steps"][0]["detail"] == "APIError"
        elif failure:
            with pytest.raises(APIError) as caught:
                call(client)
            error = caught.value
            assert (error.status_code, error.code, error.message) == (403, "denied", "access denied")
            expected = dict(status=error.status_code, error=error.code, message=error.message)
        else:
            expected = call(client)
    assert len(requests) == len(responses)
    sdk_requests, requests = requests, []
    workspace("cli")
    stdout = invoke(command, code, capsys)
    assert requests == sdk_requests
    if output == "verify":
        assert json.loads(Path("report.json").read_text()) == expected
    if expected is None:
        assert stdout == ""
    elif output == "text" and not failure:
        assert stdout == expected
    else:
        actual = ([json.loads(line) for line in stdout.splitlines()]
                  if output == "jsonl" and not failure else json.loads(stdout))
        assert actual == TypeAdapter(Any).dump_python(expected, mode="json")


@pytest.fixture
def offline(make_client, workspace):
    workspace("local")
    with make_client(lambda request: pytest.fail(f"Unexpected request to {request.url}")) as client:
        yield client


def test_rl_env(offline, capsys):
    env = offline.rl.env("r")
    assert invoke("rl env r", 0, capsys) == (
        f"export TINKER_BASE_URL={env['TINKER_BASE_URL']}\n"
        'export TINKER_API_KEY="tml-$NEXCLOUD_API_KEY"\n'
    )


def test_inference_url(offline, capsys):
    assert json.loads(invoke("inference url r", 0, capsys)) == {
        "openai_base_url": offline.inference.openai_base_url("r")
    }


def test_guide(offline, capsys):
    # The guide has no SDK equivalent and reads only a bundled Markdown file.
    reference = Path(__file__).parents[1] / "skills/nextron-cloud/references/api.md"
    assert invoke("guide api", 0, capsys) == reference.read_text(encoding="utf-8") + "\n"


@pytest.mark.parametrize("code", [0, 1])
def test_check(offline, capsys, code):
    if code:
        Path("train.jsonl").write_text("invalid\n")
    check = data.check_file("train.jsonl")
    assert json.loads(invoke("datasets check train.jsonl", code, capsys)) == dict(
        ok=check.ok, kind=check.kind, samples=check.samples, chars=check.chars, errors=check.errors
    )


def test_prepare(offline, capsys, workspace):
    rows = "q,a\none,1\ntwo,2\nthree,3\nfour,4\n"
    Path("rows.csv").write_text(rows)
    expected = data.prepare_file("rows.csv", "out", val_fraction=0.5, seed=7, prompt_column=["q"], response_column="a")
    files = {p.name: p.read_bytes() for p in Path("out").iterdir()}
    workspace("cli")
    Path("rows.csv").write_text(rows)
    command = "datasets prepare rows.csv --out-dir out --val-fraction 0.5 --seed 7 --prompt-column q --response-column a"
    assert json.loads(invoke(command, 0, capsys)) == expected
    assert {p.name: p.read_bytes() for p in Path("out").iterdir()} == files


def test_usage_error(offline, capsys):
    assert invoke("jobs create", 2, capsys) == ""
