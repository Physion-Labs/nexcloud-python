"""Verify NexCloud. Explicit job steps (including fast) can incur charges.
The dataset step deletes non-sample nextron-verify-* datasets older than one hour in your organisation."""

import argparse
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import NexTron, write_jsonl
from ._client import _verification, storage_client
from .types import Billing, ChatCompletion, TrainingParams


class _CheckFailure(Exception):
    """A fixed diagnostic safe to include in the report."""


def _reads(client: NexTron) -> str:
    client.me()
    client._get("/v1/status")
    client.models()
    client.layouts()
    client.datasets.list()
    jobs = [job for job in client.jobs.list() if job.state == "succeeded"]
    if not jobs:
        return "Skipped job reads because no job has succeeded"
    job = next((j for j in jobs if j.checkpoint_ready), jobs[0])
    client.jobs.metrics(job.id)
    client.jobs.progress(job.id)
    for _ in client.jobs.events(job.id):
        pass
    client.jobs.billing(job.id)
    for _ in client.jobs.logs(job.id):
        pass
    client.jobs.telemetry(job.id)
    if not job.checkpoint_ready:
        return "Skipped checkpoint reads because no checkpoint is ready"
    client.jobs.checkpoint(job.id)
    client.jobs.manifest(job.id)
    with tempfile.TemporaryDirectory() as tmp:
        client.jobs.export(job.id, Path(tmp) / "export.zip").stat()
    return ""


def _estimate(client: NexTron) -> str:
    sample = next((d for d in client.datasets.list() if d.sample and d.state == "ready" and d.kind == "chat"), None)
    if sample is None:
        raise _CheckFailure("No ready chat sample")
    for model in client.models():
        if "lora" in model.methods or "full" in model.methods:
            client.jobs.estimate(model=model.id, dataset_id=sample.id, params={
                "train_type": "lora" if "lora" in model.methods else "full", "max_steps": 10,
            })
            return ""
    raise _CheckFailure("No model supports chat training")


_DEFAULT = ("reads", "estimate", "dataset")
_FAST = (*_DEFAULT, "support", "train", "cancel", "inference", "billing")
_STEPS = (*_FAST, "continue_merge")
_PROMPT = "What is the verification code word? Reply with just the word."
_PREFIX = "nextron-verify-"


@dataclass
class _Run:
    client: NexTron
    name: str
    model: str
    count: int
    wait_seconds: float
    gpu: bool
    word: str | None
    expected: str | None
    dataset_id: str | None
    job_id: str | None
    uploaded: str | None = None

    deadline: float | None = None
    queued_timeout: bool = False

    cleanup: list[dict[str, Any]] = field(default_factory=list)

    def clean(self, name: str, action: Callable[[str], Any], resource: str) -> None:
        try:
            action(resource)
        except Exception as exc:
            entry = dict(name=name, id=resource, detail=type(exc).__name__)
            self.cleanup.append(entry)
            try:
                action(resource)
            except Exception as retry:
                entry.update(retry_error=type(retry).__name__)
            else:
                entry.update(retry="succeeded")

    @property
    def timeout(self) -> float:
        if self.deadline is None:
            return self.wait_seconds
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return min(self.wait_seconds, remaining)

    def dataset(self, row: dict[str, Any]) -> None:
        datasets = self.client.datasets
        cutoff = time.time() - 3600
        for item in datasets.list():
            if not item.sample and item.name.startswith(_PREFIX) and item.created < cutoff:
                try:
                    datasets.delete(item.id)
                except Exception as exc:
                    row.setdefault("warnings", []).append(dict(dataset_id=item.id, detail=type(exc).__name__))
        word = uuid.uuid4().hex[:10]
        row["code_word"] = word
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{_PREFIX}{self.name}-chat.jsonl"
            write_jsonl(({"question": _PROMPT, "answer": word} for _ in range(128)), path)
            self.uploaded = datasets.upload(path, name=path.stem).id
        row["dataset_id"] = self.uploaded
        if datasets.wait(self.uploaded, timeout=self.timeout, poll_interval=2).state != "ready":
            raise _CheckFailure("Dataset check failed")
        datasets.download_url(self.uploaded)
        if not self.dataset_id:
            self.dataset_id = self.uploaded
            self.word = word

    def support(self, row: dict[str, Any]) -> None:
        support = self.client.support
        ticket = support.create(subject=self.name, body=self.name)
        row["ticket_id"] = ticket.id
        try:
            if not any(t.id == ticket.id for t in support.list()):
                raise _CheckFailure("Ticket missing from list")
            thread = support.get(ticket.id)
            if thread.subject != self.name or not any(m.body == self.name for m in thread.messages):
                raise _CheckFailure("Ticket content mismatch")
        finally:
            self.clean("support.close", support.close, ticket.id)

    def submit(self, row: dict[str, Any]) -> str:
        if not self.dataset_id:
            raise _CheckFailure("Run dataset first or supply --dataset-id")
        job = self.client.jobs.create(model=self.model, dataset_id=self.dataset_id, name=self.name,
                                      params={"train_type": "lora", "max_steps": self.count})
        row["job_id"] = job.id
        return job.id

    def train(self, row: dict[str, Any]) -> None:
        jobs = self.client.jobs
        if self.word:
            row["code_word"] = self.word
        job_id = self.submit(row)
        try:
            budget = self.timeout
            try:
                job = jobs.wait(job_id, timeout=budget / 2 if self.gpu else budget, poll_interval=2)
            except TimeoutError:
                if not self.gpu:
                    raise
                # Reuse the reservation for the second half of the wait budget.
                job = jobs.wait(job_id, timeout=budget / 2, poll_interval=2)
        except Exception as error:
            try:
                if isinstance(error, TimeoutError) and self.gpu and jobs.get(job_id).state == "queued":
                    self.queued_timeout = True
                    row["inconclusive"] = True
                    raise _CheckFailure("Job still queued at timeout") from error
                raise
            finally:
                self.clean("jobs.cancel", jobs.cancel, job_id)
        if job.state != "succeeded":
            raise _CheckFailure("Training did not succeed")
        started = (job.timeline or {}).get("training")
        if started is not None:
            row["startup_seconds"] = started - job.created
        gpu_hours = getattr(job, "gpu_hours", None)
        if isinstance(gpu_hours, (int, float)) and math.isfinite(gpu_hours):
            row["gpu_hours"] = gpu_hours
        points = sorted(jobs.metrics(job_id), key=lambda point: point.step)
        if [p.step for p in points] != list(range(1, self.count + 1)):
            raise _CheckFailure("Expected one metric per training step")
        if not all(math.isfinite(p.loss) and math.isfinite(p.step_time_s) for p in points):
            raise _CheckFailure("Non-finite training metric")
        row["step_seconds"] = [p.step_time_s for p in points]
        row["loss"] = [p.loss for p in points]
        row["tokens_per_second"] = [p.tokens_per_s_total for p in points]
        jobs.wait_checkpoint(job_id, timeout=self.timeout, poll_interval=2)
        checkpoint = jobs.checkpoint(job_id)
        if not checkpoint.files or checkpoint.step != self.count:
            raise _CheckFailure("Missing final checkpoint")
        with storage_client(timeout=self.timeout) as storage:
            with storage.stream("GET", checkpoint.files[0].url, headers={"Range": "bytes=0-0"}) as response:
                response.raise_for_status()
                if not next(response.iter_bytes(), None):
                    raise _CheckFailure("Empty checkpoint file")
        self.job_id = job_id

    def continue_merge(self, row: dict[str, Any]) -> None:
        if not self.gpu or self.model != "qwen3.5-4b" or not self.dataset_id:
            raise _CheckFailure("Requires --gpu, qwen3.5-4b and a checked dataset")
        jobs = self.client.jobs
        deadline = time.monotonic() + min(self.timeout, 1500)

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError
            return seconds

        params: TrainingParams = {"train_type": "lora", "seed": 42, "max_steps": 5, "lora_save": "adapter"}
        for phase in ("adapter", "merged"):
            remaining()
            job_id = jobs.create(model=self.model, layout="1x8-h100", dataset_id=self.dataset_id, name=f"{self.name}-{phase}",
                                 params=params).id
            row[f"{phase}_job_id"] = job_id
            try:
                job = jobs.wait(job_id, timeout=remaining(), poll_interval=2)
            except Exception as error:
                try:
                    if isinstance(error, TimeoutError) and jobs.get(job_id).state == "queued":
                        row["inconclusive"] = True
                        raise _CheckFailure(f"{phase} job still queued at timeout") from error
                    raise
                finally:
                    self.clean("jobs.cancel", jobs.cancel, job_id)
            if job.state != "succeeded":
                raise _CheckFailure(f"{phase} training did not succeed")
            jobs.wait_checkpoint(job_id, timeout=remaining(), poll_interval=2)
            checkpoint = jobs.checkpoint(job_id)
            if checkpoint.step != 5:
                raise _CheckFailure(f"Missing final {phase} checkpoint")
            files = {f.name for f in checkpoint.files if f.bytes > 0}
            if phase == "adapter":
                if not {"adapter_config.json", "adapter_model.safetensors"} <= files:
                    raise _CheckFailure("Missing adapter files")
                params = {**params, "from_job": job_id, "lora_save": "merged"}
            else:
                weights = any(name.startswith("model") and name.endswith(".safetensors") for name in files)
                if not weights or "config.json" not in files or "adapter_config.json" in files:
                    raise _CheckFailure("Missing merged model or unexpected adapter")
                remaining()
                with tempfile.TemporaryDirectory() as tmp:
                    jobs.download_checkpoint(job_id, tmp, include=["*.json"])

    def cancel(self, row: dict[str, Any]) -> None:
        jobs = self.client.jobs
        job_id = self.submit(row)
        jobs.cancel(job_id)
        job = jobs.wait(job_id, timeout=self.timeout, poll_interval=2)
        timeline = job.timeline or {}
        if job.state != "cancelled" or any(timeline.get(k) is not None for k in ("starting", "training")) or job.tokens_trained:
            raise _CheckFailure("Job was not cancelled before start")
        bill = self.wait_bill(job_id)
        if bill.charged_credits or bill.billing not in ("released", "not_metered", "settled"):
            raise _CheckFailure("Cancelled job charged or hold outstanding")

    def trained(self) -> str:
        if not self.job_id:
            raise _CheckFailure("Run train first or supply --job-id")
        return self.job_id

    def wait_bill(self, job_id: str) -> Billing:
        deadline = _verification.get()
        assert deadline is not None
        while True:
            bill = self.client.jobs.billing(job_id)
            if bill.billing != "held":
                return bill
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(2, remaining))
        raise _CheckFailure("Billing hold still outstanding at timeout")

    def billing(self, row: dict[str, Any]) -> None:
        job_id = self.trained()
        bill = self.wait_bill(job_id)
        if bill.billing == "not_metered" and not bill.charged_credits:
            row.update(skipped=True, detail="Job is not metered")
            return
        if bill.billing != "settled":
            raise _CheckFailure("Unsettled hold")
        row["charged_credits"] = bill.charged_credits
        unit = 1_000_000
        if bill.usage_charged is not None:
            row["pricing"] = "token_prices"
            prices = bill.token_prices
            if not prices or not prices.keys() >= bill.usage_charged.keys():
                raise _CheckFailure("Missing token prices")
            total = sum(count * prices[kind] for kind, count in bill.usage_charged.items())
        elif bill.price_per_hour is not None:
            row["pricing"] = "price_per_hour"
            if bill.seconds_charged is None:
                raise _CheckFailure("Missing billed seconds")
            total = bill.seconds_charged * bill.price_per_hour
            unit = 3600
        elif bill.price_per_mtok is not None and bill.tokens_charged is not None:
            row["pricing"] = "price_per_mtok"
            tokens = self.client.jobs.get(job_id).tokens_trained
            if tokens is not None and tokens != bill.tokens_charged:
                raise _CheckFailure("Training token count mismatch")
            total = bill.tokens_charged * bill.price_per_mtok
        elif bill.price_per_mtok is None and bill.charged_credits == 0:
            row["pricing"] = "none"
            return
        else:
            raise _CheckFailure("Missing billing details")
        if bill.charged_credits != (total + unit - 1) // unit:
            raise _CheckFailure("Charge mismatch")

    def inference(self, row: dict[str, Any]) -> None:
        job_id = self.trained()
        expected = self.expected or self.word
        if not expected:
            raise _CheckFailure("Supply --code-word or --expect-answer")
        inference = self.client.inference
        start = time.monotonic()
        run = inference.start(job_id=job_id, name=self.name, max_hours=1)
        row["run_id"] = run.id
        try:
            ready = inference.wait(run.id, timeout=self.timeout)
            row["ready_seconds"] = time.monotonic() - start
            start = time.monotonic()
            reply = self.client._post(inference.openai_base_url(run.id) + "/chat/completions", {
                "model": ready.model, "messages": [{"role": "user", "content": _PROMPT}],
                "temperature": 0, "max_tokens": 128, "stream": False,
            })
            row["latency_seconds"] = time.monotonic() - start
            answer = ChatCompletion.model_validate(reply).choices[0].message.content
            if expected not in (answer or ""):
                raise _CheckFailure("Unexpected inference answer")
        finally:
            inference.stop(run.id)

    def check(self, name: str) -> dict[str, Any]:
        start = time.monotonic()
        row: dict[str, Any] = dict(name=name, ok=True, skipped=False, detail="")
        token = _verification.set(min(start + self.wait_seconds, self.deadline or math.inf))
        try:
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise TimeoutError
            if self.queued_timeout and name in ("billing", "inference"):
                row.update(skipped=True, detail="Training still queued at timeout")
            elif name in ("reads", "estimate"):
                detail = (_reads if name == "reads" else _estimate)(self.client)
                row.update(detail=detail, skipped=bool(detail))
            else:
                getattr(self, name)(row)
        except Exception as exc:
            # Transfer and server errors can include signed URLs or credentials.
            if not isinstance(exc, _CheckFailure):
                row.pop("inconclusive", None)
            row.update(ok=False, detail=str(exc) if isinstance(exc, _CheckFailure) else type(exc).__name__)
        finally:
            _verification.reset(token)
        row["seconds"] = time.monotonic() - start
        return row


def run(client: NexTron, steps: Iterable[str] | None = None, *, model: str = "qwen3.5-4b",
        steps_count: int = 3, timeout: float | None = None, gpu: bool = False,
        dataset_id: str | None = None, job_id: str | None = None, code_word: str | None = None,
        expect_answer: str | None = None) -> dict[str, Any]:
    """Run checks in order, or overlap independent checks with steps=["fast"]."""
    names = list(_DEFAULT if steps is None else steps)
    fast = names == ["fast"]
    if fast:
        names = list(_FAST)
    if not names or len(set(names)) != len(names) or any(name not in _STEPS for name in names):
        raise ValueError("Choose fast or unique steps from " + ",".join(_STEPS))
    if timeout is None:
        timeout = 600 if gpu else (120 if fast else 1800)
    if steps_count < 1 or timeout <= 0 or not math.isfinite(timeout) or (gpu and expect_answer is not None):
        raise ValueError("Invalid count, timeout or GPU answer override")
    if job_id and "train" in names:
        raise ValueError("Choose train or an existing job")
    url = client._http.base_url.copy_with(username=None, password=None, query=None, fragment=None)
    base_url = str(url).rstrip("/").replace(client._api_key, "[redacted]")
    session = _Run(client, "sit-" + uuid.uuid4().hex[:16], model, steps_count, timeout, gpu,
                   code_word, expect_answer, dataset_id, job_id)
    rows: dict[str, dict[str, Any]] = {}
    try:
        if fast:
            if not gpu:
                session.deadline = time.monotonic() + 300
            with ThreadPoolExecutor(max_workers=5) as pool:
                pending = {n: pool.submit(session.check, n) for n in ("reads", "estimate", "support")}
                rows["dataset"] = session.check("dataset")
                pending["cancel"] = pool.submit(session.check, "cancel")
                rows["train"] = session.check("train")
                pending["billing"] = pool.submit(session.check, "billing")
                rows["inference"] = session.check("inference")
                rows.update({n: future.result() for n, future in pending.items()})
        else:
            for name in names:
                rows[name] = session.check(name)
    finally:
        if session.uploaded:
            try:
                client.datasets.delete(session.uploaded)
            except Exception as exc:
                rows["dataset"].update(ok=False, detail="Dataset cleanup failed (" + type(exc).__name__ + ")")
    ok = all(row["ok"] for row in rows.values()) and not _cleanup_failures(session.cleanup)
    return dict(ok=ok, base_url=base_url, cleanup=session.cleanup, steps=[rows[n] for n in names])


def _cleanup_failures(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in entries if entry.get("retry") != "succeeded"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", default=",".join(_DEFAULT), help="fast or comma-separated " + ",".join(_STEPS))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--model", default="qwen3.5-4b")
    parser.add_argument("--steps-count", type=int, default=3)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--dataset-id")
    parser.add_argument("--job-id")
    parser.add_argument("--code-word")
    parser.add_argument("--expect-answer")
    options = vars(parser.parse_args(argv))
    path = options.pop("json")
    try:
        with NexTron() as client:
            report = run(client, options.pop("steps").split(","), **options)
        output = json.dumps(report, indent=2, allow_nan=False)
        if path:
            path.write_text(output + "\n", encoding="utf-8")
        print(output)
        cleanup = _cleanup_failures(report["cleanup"])
        for entry in cleanup:
            print("Cleanup failed: {name} ({id}): {retry_error}".format(**entry), file=sys.stderr)
        if cleanup:
            return 1
        failures = [row for row in report["steps"] if not row["ok"]]
        if failures and all(row.get("inconclusive") for row in failures):
            return 2
        return 0 if report["ok"] else 1
    except Exception as exc:
        print(f"Verification failed ({type(exc).__name__}). Check client settings, steps and output path.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
