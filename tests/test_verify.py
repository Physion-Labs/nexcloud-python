import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from nextron_cloud import verify


def test_reads_checks_service_status(make_client, monkeypatch):
    requests = []

    def handle(request):
        if request.url.path == "/v1/status":
            requests.append(request.method)
            return httpx.Response(403, json={"message": "Forbidden"})
        return httpx.Response(200, json=[])

    client = make_client(handle)
    monkeypatch.setattr(client, "me", Mock())
    report = verify.run(client, ["reads"])
    assert requests == ["GET"]
    assert not report["ok"] and not report["steps"][0]["ok"]


def test_default_checks(make_client, monkeypatch):
    client = make_client(lambda request: httpx.Response(200, json=[]))
    monkeypatch.setattr(client, "me", Mock())
    monkeypatch.setattr(client, "models", Mock(return_value=[SimpleNamespace(id="model", methods={"lora"})]))
    sample = SimpleNamespace(sample=True, state="ready", kind="chat", id="sample")
    datasets = Mock()
    datasets.list.return_value = [sample]
    datasets.upload.return_value.id = "temporary"
    datasets.wait.return_value.state = "ready"
    monkeypatch.setattr(client, "datasets", datasets)
    estimate = Mock()
    monkeypatch.setattr(client.jobs, "estimate", estimate)

    report = verify.run(client)
    assert report["ok"] and report["base_url"] == "https://api.test"
    assert [row["name"] for row in report["steps"]] == ["reads", "estimate", "dataset"]
    assert [row["skipped"] for row in report["steps"]] == [True, False, False]
    assert "job" in report["steps"][0]["detail"]
    assert all(row["seconds"] >= 0 for row in report["steps"])
    estimate.assert_called_once_with(model="model", dataset_id="sample", params={"train_type": "lora", "max_steps": 10})
    datasets.download_url.assert_called_once_with("temporary")
    datasets.delete.assert_called_once_with("temporary")


@pytest.mark.parametrize("failure", ["invalid", "timeout", "delete"])
def test_dataset_failure(make_client, monkeypatch, failure):
    client = make_client(lambda request: httpx.Response(200, json=[]))
    datasets = Mock()
    datasets.list.return_value = []
    monkeypatch.setattr(client, "datasets", datasets)
    datasets.upload.return_value.id = "temporary"
    datasets.wait.return_value.state = "invalid" if failure == "invalid" else "ready"
    if failure == "timeout":
        datasets.wait.side_effect = TimeoutError("nk_test")
    if failure == "delete":
        datasets.delete.side_effect = RuntimeError("nk_test")
    report = verify.run(client, ["dataset"])
    datasets.delete.assert_called_once_with("temporary")
    assert not report["ok"] and not report["steps"][0]["skipped"]
    assert "nk_test" not in json.dumps(report)


def test_cli_failure_continues(make_client, monkeypatch, tmp_path, capsys):
    client = make_client(lambda request: httpx.Response(403, json={"message": "nk_test"}))
    monkeypatch.setattr(verify, "NexTron", lambda: client)
    path = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["verify", "--steps", "estimate,reads", "--json", str(path)])
    assert verify.main() == 1
    captured = capsys.readouterr()
    assert "nk_test" not in captured.out + captured.err + path.read_text()
    report = json.loads(path.read_text())
    assert report == json.loads(captured.out)
    assert not report["ok"]
    assert [row["name"] for row in report["steps"]] == ["estimate", "reads"]
    assert all(not row["ok"] for row in report["steps"])


def test_cli_reads_completed_job(make_client, monkeypatch, capsys):
    client = make_client(lambda request: httpx.Response(200, json=[]))
    monkeypatch.setattr(client, "me", Mock())
    jobs = Mock()
    jobs.list.return_value = [SimpleNamespace(state="succeeded", id="done", checkpoint_ready=True)]
    jobs.events.return_value = iter([])
    jobs.logs.return_value = iter([])
    monkeypatch.setattr(client, "jobs", jobs)
    monkeypatch.setattr(verify, "NexTron", lambda: client)
    monkeypatch.setattr("sys.argv", ["verify", "--steps", "reads"])
    assert verify.main() == 0
    step, = json.loads(capsys.readouterr().out)["steps"]
    assert step["ok"] and not step["skipped"]
    jobs.metrics.assert_called_once_with("done")
    jobs.manifest.assert_called_once_with("done")
    jobs.export.assert_called_once()


def test_support_cli(make_client, monkeypatch, capsys):
    from nextron_cloud import cli

    ticket = dict(id="t", status="open", opened_by="a", created_at=1, updated_at=1)
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/close"):
            return httpx.Response(204)
        if request.method == "POST":
            data = json.loads(request.content)
            assert data["subject"].startswith("sit-")
            ticket.update(subject=data["subject"], messages=[
                {"from": "customer", "author": "a", "body": data["body"], "at": 1}])
        elif request.url.path.endswith("/support"):
            return httpx.Response(200, json=[ticket])
        return httpx.Response(200, json=ticket)

    client = make_client(handler)
    monkeypatch.setattr(verify, "NexTron", lambda: client)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["verify", "--steps", "support"])
    assert exit_info.value.code == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert calls[-1].endswith("/t/close")


def test_missing_ticket(make_client):
    client = make_client(lambda request: httpx.Response(500))
    client.support = Mock()
    client.support.list.return_value = []
    client.support.create.return_value.id = "t"
    assert not verify.run(client, ["support"])["ok"]
    client.support.close.assert_called_once_with("t")


@pytest.fixture
def cluster(make_client):
    def handler(request):
        if request.url.host == "missing.test":
            return httpx.Response(403)
        if request.url.host == "storage.test":
            assert request.headers["Range"] == "bytes=0-0"
            assert "authorization" not in request.headers
            return httpx.Response(206, content=b"x")
        assert request.url.path == "/v1/inference/i/v1/chat/completions"
        assert "answer42" not in request.content.decode()
        return httpx.Response(200, json={"id": "c", "model": "m", "choices": [
            {"index": 0, "message": {"content": "answer42!"}}]})

    client = make_client(handler)
    client.jobs = Mock()
    jobs = client.jobs
    jobs.create.return_value.id = "j"
    jobs.wait.return_value = SimpleNamespace(state="succeeded", timeline={"training": 4}, created=1)
    jobs.metrics.return_value = [SimpleNamespace(step=i, loss=1, step_time_s=2, tokens_per_s_total=10)
                                 for i in range(1, 4)]
    jobs.checkpoint.return_value = SimpleNamespace(step=3, files=[SimpleNamespace(url="https://storage.test/file")])
    jobs.get.return_value.tokens_trained = 101
    jobs.billing.return_value = SimpleNamespace(billing="settled", usage_charged=None, price_per_hour=None, tokens_charged=101,
                                                price_per_mtok=10000, charged_credits=2)
    client.inference.start = Mock(return_value=SimpleNamespace(id="i"))
    client.inference.wait = Mock(return_value=SimpleNamespace(model="m"))
    client.inference.stop = Mock()
    return client


def test_train_and_serve(cluster):
    report = verify.run(cluster, ["train", "billing", "inference"], dataset_id="d", code_word="answer42", gpu=True)
    assert report["ok"], report
    train, billing, inference = report["steps"]
    assert train["step_seconds"] == [2] * 3 and train["startup_seconds"] == 3
    assert train["loss"] == [1] * 3
    assert train["tokens_per_second"] == [10] * 3
    assert billing["charged_credits"] == 2
    assert inference["latency_seconds"] >= 0 and inference["ready_seconds"] >= 0
    assert cluster.inference.start.call_args.kwargs["job_id"] == "j"
    cluster.inference.stop.assert_called_once_with("i")


@pytest.mark.parametrize("failure", ["duplicate", "checkpoint", "timeout", "queued", "link"])
def test_train_errors(cluster, failure):
    jobs = cluster.jobs
    if failure == "duplicate":
        jobs.metrics.return_value[-1].step = 1
    elif failure == "checkpoint":
        jobs.checkpoint.return_value.files = []
    elif failure == "link":
        jobs.checkpoint.return_value.files[0].url = "https://missing.test/file?signature=nk_test"
    else:
        jobs.wait.side_effect = TimeoutError
        jobs.get.return_value.state = "queued" if failure == "queued" else "running"
    report = verify.run(cluster, ["train"], dataset_id="d", gpu=True, timeout=1)
    assert not report["ok"] and "nk_test" not in json.dumps(report)
    assert report["steps"][0].get("inconclusive", False) == (failure == "queued")
    if failure in ("timeout", "queued"):
        jobs.cancel.assert_called_once_with("j")


@pytest.mark.parametrize("failure", ["wrong", "timeout"])
def test_stop_on_failure(cluster, failure):
    if failure == "timeout":
        cluster.inference.wait.side_effect = TimeoutError
    report = verify.run(cluster, ["inference"], job_id="j", expect_answer="different")
    assert not report["ok"]
    cluster.inference.stop.assert_called_once_with("i")


@pytest.mark.parametrize("state,charge,ok", [("released", 0, True), ("settled", 1, False)])
def test_cancel(cluster, state, charge, ok):
    cluster.jobs.wait.return_value = SimpleNamespace(state="cancelled", timeline={}, tokens_trained=0)
    cluster.jobs.billing.return_value = SimpleNamespace(billing=state, charged_credits=charge)
    assert verify.run(cluster, ["cancel"], dataset_id="d")["ok"] == ok
    cluster.jobs.cancel.assert_called_once_with("j")


def test_billing(cluster):
    bill = cluster.jobs.billing.return_value
    bill.charged_credits = 0
    assert not verify.run(cluster, ["billing"], job_id="j")["ok"]
    bill.billing = "not_metered"
    assert verify.run(cluster, ["billing"], job_id="j")["steps"][0]["skipped"]


def test_sweep_and_reuse(cluster):
    datasets = cluster.datasets = Mock()
    datasets.list.return_value = [SimpleNamespace(name=name, id=name, created=ts, sample=sample)
                                  for name, ts, sample in [("nextron-verify-old", 0, False),
                                                           ("nextron-verify-new", verify.time.time(), False),
                                                           ("mine", 0, False), ("nextron-verify-sample", 0, True)]]
    words = []

    def upload(path, name):
        assert name.startswith("nextron-verify-")
        words.append(json.loads(path.read_text().splitlines()[0])["messages"][-1]["content"])
        return SimpleNamespace(id="new")

    datasets.upload.side_effect = upload
    datasets.wait.return_value.state = "ready"
    report = verify.run(cluster, ["dataset", "train"])
    assert report["ok"], report
    assert report["steps"][1]["code_word"] == words[0]
    assert cluster.jobs.create.call_args.kwargs["dataset_id"] == "new"
    assert [call.args for call in datasets.delete.call_args_list] == [("nextron-verify-old",), ("new",)]


@pytest.mark.parametrize("status,calls", [(500, 2), (503, 2), (429, 2), (403, 1)])
def test_verification_retries(make_client, status, calls):
    handler = Mock(side_effect=lambda request: httpx.Response(status))
    assert not verify.run(make_client(handler), ["estimate"])["ok"]
    assert handler.call_count == calls


def test_fast(cluster, monkeypatch):
    monkeypatch.setattr(verify, "_reads", lambda client: "")
    monkeypatch.setattr(verify, "_estimate", lambda client: "")
    monkeypatch.setattr(verify._Run, "support", lambda self, row: None)
    cluster.datasets = Mock()
    cluster.datasets.list.return_value = []
    cluster.datasets.upload.return_value.id = "d"
    cluster.datasets.wait.return_value.state = "ready"
    cluster.jobs.create.side_effect = lambda **kw: SimpleNamespace(id=verify.uuid.uuid4().hex)
    cancelled = set()
    cluster.jobs.cancel.side_effect = cancelled.add
    success = cluster.jobs.wait.return_value
    bill = cluster.jobs.billing.return_value
    cluster.jobs.wait.side_effect = lambda id, **kw: (
        SimpleNamespace(state="cancelled", timeline={}, tokens_trained=0) if id in cancelled else success)
    cluster.jobs.billing.side_effect = lambda id: (
        SimpleNamespace(billing="released", charged_credits=0) if id in cancelled else bill)
    report = verify.run(cluster, ["fast"], expect_answer="answer42")
    assert report["ok"], report
    assert [r["name"] for r in report["steps"]] == list(verify._FAST)
    cluster.datasets.delete.assert_called_once_with("d")


def test_queued_exit(cluster, monkeypatch, capsys):
    cluster.jobs.wait.side_effect = TimeoutError
    cluster.jobs.get.return_value.state = "queued"
    monkeypatch.setattr(verify, "NexTron", lambda: cluster)
    assert verify.main(["--gpu", "--steps", "train,inference,billing", "--dataset-id", "d"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and all(row["skipped"] for row in report["steps"][1:])
    assert cluster.jobs.wait.call_count == 2
    cluster.jobs.create.assert_called_once()


@pytest.mark.parametrize("step", ["billing", "cancel"])
def test_delayed_settlement(cluster, step):
    jobs = cluster.jobs
    jobs.wait.return_value = SimpleNamespace(state="cancelled", timeline={}, tokens_trained=0)
    final = jobs.billing.return_value if step == "billing" else SimpleNamespace(billing="released", charged_credits=0)
    jobs.billing.side_effect = [SimpleNamespace(billing="held"), final]
    assert verify.run(cluster, [step], job_id="j", dataset_id="d")["ok"]
    assert jobs.billing.call_count == 2


@pytest.mark.parametrize("shape,fields", [
    ("price_per_hour", dict(price_per_hour=100, seconds_charged=37, token_prices={"train": 20})),
    ("token_prices", dict(token_prices={"sample": 30, "prefill": 6},
                          usage_charged={"sample": 33333, "prefill": 2})),
    ("price_per_mtok", {}),
])
def test_charge_shapes(cluster, shape, fields):
    bill = cluster.jobs.billing.return_value
    vars(bill).update(fields)
    row = verify.run(cluster, ["billing"], job_id="j")["steps"][0]
    assert row["ok"] and row["pricing"] == shape
    bill.charged_credits = 3
    assert not verify.run(cluster, ["billing"], job_id="j")["ok"]


@pytest.mark.parametrize("timeout,delays", [(10, [3]), (1, [])])
def test_rate_limit_budget(make_client, monkeypatch, timeout, delays):
    handler = Mock(side_effect=lambda request: httpx.Response(429, headers={"Retry-After": "3"}))
    client = make_client(handler)
    slept = []
    monkeypatch.setattr(verify.time, "sleep", slept.append)
    assert not verify.run(client, ["estimate"], timeout=timeout)["ok"]
    assert slept == delays and handler.call_count == 1 + len(delays)


def test_sweep_warning(cluster):
    datasets = cluster.datasets = Mock()
    datasets.list.return_value = [SimpleNamespace(name="nextron-verify-old", id="old", created=0, sample=False)]
    datasets.delete.side_effect = [RuntimeError("private"), None]
    datasets.upload.return_value.id = "new"
    datasets.wait.return_value.state = "ready"
    report = verify.run(cluster, ["dataset"])
    assert report["ok"]
    assert report["steps"][0]["warnings"] == [{"dataset_id": "old", "detail": "RuntimeError"}]
    datasets.delete.assert_called_with("new")


def test_close_failure(cluster):
    support = cluster.support = Mock()
    support.create.return_value.id = "t"
    support.list.return_value = []
    support.close.side_effect = [RuntimeError, None]
    report = verify.run(cluster, ["support"])
    assert report["steps"][0]["detail"] == "Ticket missing from list"
    assert report["cleanup"] == [dict(name="support.close", id="t", detail="RuntimeError", retry="succeeded")]


def test_cancel_failure(cluster):
    cluster.jobs.wait.side_effect = TimeoutError
    cluster.jobs.cancel.side_effect = RuntimeError
    report = verify.run(cluster, ["train"], dataset_id="d")
    assert report["steps"][0]["detail"] == "TimeoutError"
    assert report["cleanup"][0]["retry_error"] == "RuntimeError"
    assert cluster.jobs.cancel.call_count == 2


@pytest.mark.parametrize("step", ["cancel", "billing"])
def test_hold_timeout(cluster, monkeypatch, step):
    now = [0.0]
    monkeypatch.setattr(verify.time, "sleep", lambda delay: now.append(now[-1] + delay))
    monkeypatch.setattr(verify.time, "monotonic", lambda: now[-1])
    cluster.jobs.wait.return_value = SimpleNamespace(state="cancelled", timeline={}, tokens_trained=0)
    cluster.jobs.billing.return_value.billing = "held"
    report = verify.run(cluster, [step], dataset_id="d", job_id="j", timeout=3)
    assert not report["ok"] and now == [0, 2, 3]
    assert cluster.jobs.billing.call_count == 3


@pytest.mark.parametrize("expired", [True, False])
def test_billing_deadline(cluster, monkeypatch, expired):
    now = [0.0]
    monkeypatch.setattr(verify.time, "monotonic", lambda: now[-1])
    monkeypatch.setattr(verify.time, "sleep", lambda delay: now.append(now[-1] + delay))
    billing = cluster.jobs.billing

    def trained(run):
        if expired:
            now.append(4)
        return "j"

    monkeypatch.setattr(verify._Run, "trained", trained)
    if not expired:
        billing.side_effect = [SimpleNamespace(billing="held")] * 2 + [billing.return_value]
    assert verify.run(cluster, ["billing"], job_id="j", timeout=3)["ok"]
    assert billing.call_count == (1 if expired else 3)


def test_no_billing_details(cluster):
    bill = cluster.jobs.billing.return_value
    bill.price_per_mtok = bill.tokens_charged = None
    bill.charged_credits = 0
    row = verify.run(cluster, ["billing"], job_id="j")["steps"][0]
    assert row["ok"] and row["pricing"] == "none" and row["charged_credits"] == 0
    bill.charged_credits = 1
    assert verify.run(cluster, ["billing"], job_id="j")["steps"][0]["detail"] == "Missing billing details"


@pytest.mark.parametrize("recovered", [True, False])
def test_cleanup_exit(cluster, monkeypatch, capsys, recovered):
    monkeypatch.setattr(verify, "NexTron", lambda: cluster)
    support = cluster.support = Mock()
    support.create.return_value.id = "t"
    support.list.return_value = [support.create.return_value]
    support.get.side_effect = lambda _: SimpleNamespace(
        subject=support.create.call_args.kwargs["subject"],
        messages=[SimpleNamespace(body=support.create.call_args.kwargs["body"])],
    )
    support.close.side_effect = [RuntimeError, None if recovered else TimeoutError]
    code = verify.main(["--steps", "support"])
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["steps"][0]["ok"], report
    assert report["ok"] is recovered
    assert code == (0 if recovered else 1)
    assert ("Cleanup failed: support.close (t): TimeoutError" in output.err) is not recovered


@pytest.fixture
def continuation(cluster):
    jobs = cluster.jobs
    jobs.create.side_effect = [SimpleNamespace(id="parent"), SimpleNamespace(id="child")]
    jobs.checkpoint.side_effect = [
        SimpleNamespace(step=5, files=[SimpleNamespace(name=name, bytes=10) for name in names])
        for names in (["adapter_config.json", "adapter_model.safetensors"], ["config.json", "model.safetensors"])
    ]
    return cluster


def test_continue_merge(continuation):
    report = verify.run(continuation, ["continue_merge"], gpu=True, dataset_id="d", timeout=1500)
    assert report["ok"], report
    jobs = continuation.jobs
    parent, child = jobs.create.call_args_list
    assert parent.kwargs["layout"] == child.kwargs["layout"] == "1x8-h100"
    params = dict(train_type="lora", seed=42, max_steps=5)
    assert parent.kwargs["params"] == dict(params, lora_save="adapter")
    assert child.kwargs["params"] == dict(params, lora_save="merged", from_job="parent")
    assert [c.args[0] for c in jobs.wait_checkpoint.call_args_list] == ["parent", "child"]
    assert jobs.download_checkpoint.call_args.args[0] == "child"
    assert not Path(jobs.download_checkpoint.call_args.args[1]).exists()
    assert jobs.download_checkpoint.call_args.kwargs["include"] == ["*.json"]


@pytest.mark.parametrize("failure", ["gpu", "model", "dataset", "failed", "queued", "timeout", "step",
                                     "adapter", "merged", "empty", "download"])
def test_continue_merge_failure(continuation, failure):
    jobs = continuation.jobs
    parent, child = jobs.checkpoint.side_effect
    jobs.checkpoint.side_effect = [parent, child]
    if failure == "failed":
        jobs.wait.return_value.state = "failed"
    elif failure in ("queued", "timeout"):
        jobs.wait.side_effect = [jobs.wait.return_value, TimeoutError("secret")]
        jobs.get.return_value.state = "queued" if failure == "queued" else "training"
    elif failure == "step":
        child.step = 4
    elif failure == "adapter":
        parent.files.pop()
    elif failure == "merged":
        child.files = parent.files
    elif failure == "empty":
        child.files[-1].bytes = 0
    elif failure == "download":
        jobs.download_checkpoint.side_effect = IOError("secret")
    report = verify.run(continuation, ["continue_merge"], gpu=failure != "gpu",
                        dataset_id=None if failure == "dataset" else "d",
                        model="other" if failure == "model" else "qwen3.5-4b")
    row = report["steps"][0]
    assert not report["ok"] and row["detail"] and "secret" not in json.dumps(report)
    assert row.get("inconclusive", False) == (failure == "queued")
    if failure in ("queued", "timeout"):
        jobs.cancel.assert_called_once_with("child")
    if failure in ("gpu", "model", "dataset"):
        jobs.create.assert_not_called()
