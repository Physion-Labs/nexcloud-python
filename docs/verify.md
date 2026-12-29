# Live verification

Set `NEXCLOUD_API_KEY` and `NEXCLOUD_BASE_URL` for the target organisation and deployment.
Use `nextron verify`, `nexcloud verify` or `python -m nextron_cloud.verify` with the same options.

```sh
nextron verify --steps reads,estimate,dataset --json report.json
```

These three default checks start no job. Reads skip unavailable job or checkpoint reads.
Estimate uses a ready chat sample. Dataset deletes non-sample datasets in this organisation
named `nextron-verify-*` older than one hour, then uploads and checks a small chat file.
Reserve that prefix for disposable data. Failed sweep deletions appear in `warnings` and the check continues.
The runner deletes its upload after the selected checks,
including on failure. The optional `support` check opens, lists, reads and closes a real ticket.

**Job and inference steps can cost money, including with `--steps fast`.** Fast runs all eight
checks, overlapping independent work. It requires an externally configured simulator for GPU-free
testing. The SDK submits normal requests in both modes. Use an isolated test account.

```sh
nextron verify --steps fast --expect-answer simulated
nextron verify --gpu --steps dataset,train,cancel,inference,billing --timeout 600
```

- `train` uses the checked upload or `--dataset-id ID`, with LoRA, `--model qwen3.5-4b`
  and `--steps-count 3` by default. It checks every metric step and probes the final checkpoint
  with a ranged GET. The generated file teaches a random code word reported with the upload.
- `continue_merge` requires `--gpu` and a checked upload or `--dataset-id ID`. It runs two billable
  Qwen3.5-4B LoRA jobs sequentially on one 8×H100 node, each with seed 42 and five steps
  regardless of `--steps-count`. It checks the final adapter files, starts the second job from
  that checkpoint, checks the merged weights are listed, and downloads the merged model's JSON
  files with SHA-256 verification. Temporary files are removed and server checkpoints expire after
  30 days. Both jobs share a wait budget capped at 1500 seconds. Use `--timeout 1500` for the full budget.
- `cancel` needs the same dataset input. It requests immediate cancellation and checks for
  training activity, charges and an outstanding hold.
- `inference` and `billing` use the successful training job or `--job-id ID`. For an existing
  job or dataset, supply `--code-word WORD` for inference. The training prompt is
  “What is the verification code word? Reply with just the word.” A simulated answer can
  override the word via `--expect-answer TEXT`. Inference checks one reply and requests a stop
  even on failure. Cancellation and billing wait for settlement within the step timeout.
  Billing reports `pricing` and checks flat token, per-kind token or hourly charges rounded up to whole cents.
  Unmetered jobs skip this check.
- `--timeout` sets seconds per wait (1800 normally, 120 for fast, 600 with `--gpu`).
  Fast shares a five-minute budget across waits. In-flight requests and cleanup can take longer.
  `--gpu` requires the code word for inference, removes the fast wait cap and reports a training job
  still queued after the wait as inconclusive. It does not select hardware or add checks.

In Python, call `verify.run(client, steps=["reads"])` after `from nexcloud import verify`.
Explicit lists run in order. Use `steps=["fast"]` for the group. The returned dict and CLI JSON
contain `ok`, `base_url` and ordered `steps` with `name`, `ok`, `skipped`, `seconds` and `detail`,
plus applicable IDs, timings and measurements. The `cleanup` list records failed ticket closes and training cancellations and their retry outcomes. The optional report file matches stdout.
Exit codes are 0 for success, 1 for failure and 2 for an inconclusive queue timeout alone
(`ok=false`, train step `inconclusive=true`). A queued timeout does not count as a pass.
