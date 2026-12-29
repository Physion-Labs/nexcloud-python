# Troubleshooting

Common problems, what they mean and what to do, before opening a support request. Each answer points to the guide
with the details. A refused request says why: the HTTP body has `error` (a short code) and `detail` (the reason); the
SDK raises `APIError` with them as `code` and `message`, and the CLI prints `{"error", "status", "message"}`. The table
of statuses is in [monitoring.md](monitoring.md#errors-from-the-api).

## Before a job starts

**The estimate or the job is refused with 422.** A setting or the data does not fit the model; `message` names it.
The usual ones:

- *Samples are too long*: in a text SFT or LoRA job a long sample is not refused but cut to `max_seq_len` (once the
  dataset's lengths are measured, the estimate's `SAMPLES_TRUNCATED` warning says how many). A refusal comes where
  cutting does not apply: samples with images or videos, GRPO prompts and DPO pairs each have their own limit; shorten
  or remove those samples and upload again. A text sample longer than `tokens_per_gpu` is the one case that a larger
  `tokens_per_gpu` (up to the model's `max_tokens_per_gpu`) fixes ([training.md](training.md)).
- *Validation sets are not available*: the model's `validation_set` is false, or the samples, after `max_seq_len`, are
  longer than its `long_context.samples_over` and `long_context.validation_set` is false ([training.md](training.md)).
- *batch_size*: taken only where the model's `batch_size` is true, and never by DPO; it is a multiple of 8 and of the
  GPU count, and the message gives the smallest and largest that fit ([training.md](training.md)).
- *A setting that only applies to another method* (for example `lora_rank` on a full job): leave it out.

**402 `insufficient_balance`.** The balance does not cover the job's estimate, which is held while the job runs. The
organisation's owner adds credit in the console (Billing). A failed job is not charged.

**402 `hard_cap_reached`.** The job would take this month's spending past the organisation's hard cap. An owner can
raise the cap in the console (Billing, Budget).

**422 `not_priced`.** That model has no price yet for this method or these settings. Choose another method or model, or
ask us ([Getting help](#getting-help)).

**429 `rate_limited`.** Too many requests from one address (about 300 a minute): wait a minute and slow the loop down.

**429, a limit of the organisation.** By default at most 10 jobs and runs queued or running and 200 datasets kept,
each version counting as one; `message` gives the organisation's own number. Wait for jobs to finish, or delete old
datasets or versions.

**The dataset is `invalid`.** `datasets.get(id).errors` (and the console's dataset list) gives the first errors, with
their line numbers where an error is about one sample; an error about the whole file has none. Fix those lines and
upload again; `check_file` runs the same check before uploading ([data.md](data.md)).

**The estimate warns `FEW_STEPS`.** Under about 20 optimizer steps, warmup and the learning-rate schedule are coarse.
More epochs, a smaller `batch_size` (where the model takes one) or more data give more steps; for DPO, more epochs or
more data.

## Signing in

**403 `terms_required`.** Each person signed in to the console accepts the Terms of Service there, and again when they
change. An API key works only while the person who made it has accepted the Terms in force: after a change, its calls
get 403 `terms_required` until that person accepts again in the console.

## While a job runs

**It stays `queued`.** The GPUs it needs are busy: `jobs.progress(id)` gives `jobs_ahead`, and
`client.models()[i].layouts` says which GPU setups have room now (`available`, `queued`); `layout="auto"` tries the
method's `layouts` in order. While the organisation has other jobs or runs on GPUs, a job also waits when its nodes and
theirs together would pass the organisation's node limit (2 by default), even when a setup shows room; a job with
nothing else running may use more. A large dataset's first job also waits while its samples are
measured ([data.md](data.md)).

**The loss does not fall (`LOSS_FLAT`).** The learning rate may be too low, or the data hard to learn from. Each
method's default is `client.models()[i].methods[m].learning_rate` (1e-5 for full training, 1e-4 for LoRA); sweep
around it ([training.md](training.md)).

**The validation loss rises (`VALIDATION_LOSS_RISING`).** The model may be overfitting: fewer steps or epochs may do
better on new data. Only the final checkpoint can be downloaded, so run again with fewer.

**The GPUs wait (`GPUS_IDLE`, `FEW_TOKENS_PER_GPU`).** Each step has a fixed cost: with too few tokens per GPU a step
leaves the GPUs waiting. A larger `batch_size` where the model takes one, or none (each GPU then packs a full row),
gives them more per step.

**It slowed down (`THROUGHPUT_DROP`).** The last steps ran well below the job's usual speed. If it continues or the
job fails, ask us with the job id.

**The loss became NaN (`LOSS_NAN`).** Training has diverged and learns nothing more. A lower `learning_rate` usually
fixes it.

**The batch is larger than asked (`BATCH_LARGER_THAN_ASKED`).** Each GPU's row must hold the longest sample, so a
dataset with long samples packs more per step. A shorter `max_seq_len` lets the batch shrink.

`LOSS_FLAT`, `LOSS_NAN`, `VALIDATION_LOSS_RISING`, `GPUS_IDLE` and `THROUGHPUT_DROP` are in `jobs.get(id).health`;
`FEW_TOKENS_PER_GPU` and `BATCH_LARGER_THAN_ASKED` are in `jobs.get(id).notices`. The job's page shows both.

## When a job fails

`jobs.get(id).failure` (a dict) says what happened (`what`), why (`why`), what to do (`fix`) and, where a change would
likely pass, the settings to retry with (`retry`); the console's Retry button uses them. A failed job is not charged.

| `failure["code"]` | meaning | what to do |
|---|---|---|
| `GPU_OUT_OF_MEMORY` | the model, its optimizer state and a step's samples needed more than a GPU's 80 GB | a smaller `batch_size` or a shorter `max_seq_len`, or more GPUs; on expert-parallel models, a shorter `max_seq_len` or more GPUs |
| `LOSS_NAN` | the updates grew so large the numbers overflowed; usually a learning rate too high | a lower `learning_rate` (`retry` suggests a tenth) |
| `SAMPLE_TOO_LONG` | a sample is longer than this training allows | shorten or remove the longest samples and upload again |
| `DATASET_INVALID` | the dataset could not be used | fix it and upload again |
| `REWARD_TIMEOUT` | a remote-reward round got no scores within 3 minutes of the GPUs writing its replies, or scores posted in its last 60 seconds did not reach the GPUs in time, or the job's rounds waited 2 hours in all for scores ([rl.md](rl.md#your-own-reward-remote)) | start `jobs.serve_rewards` right after creating the job, keep it running, then run the job again |
| `REWARD_BATCH_TOO_LARGE` | one GPU's replies of a remote-reward round, each with its sample's `metadata`, came to over 64 MB ([rl.md](rl.md#your-own-reward-remote)) | train with a smaller `batch_size` or `max_completion_length`, or keep less in each sample's `metadata` |
| `REWARD_SAMPLE_INVALID` | a sample's prompt or `metadata` holds `NaN`, `Infinity` or a number beyond the float range, which JSON cannot carry to your reward script; the job did not start ([rl.md](rl.md#your-own-reward-remote)) | use finite numbers or text where the error says, upload the dataset again and run the job on it |
| `OUR_FAULT` | a GPU server, the network or storage failed on our side, or a remote-reward round was held up on our side | run it again with the same settings |
| `UNKNOWN` | no known cause matches | read the error and the logs ([monitoring.md](monitoring.md#when-a-job-fails)); ask us if it is not clear |

A failed job shows a `resumable_step` for 7 days after it ended, while its save is kept: within them, `jobs.resume(id)`
starts a new job from that save. A job whose node fails goes back in the queue once by itself, and goes on from its last
save, or from its first step if it has none; a second node failure stops it ([training.md](training.md)). A failure that
repeats with the same settings: ask us with the job id.

## After a job

**The checkpoint download answers 410.** A checkpoint is kept 30 days after its upload, then deleted, or sooner if its
owner deleted it (`jobs.delete_checkpoint`). Download it before then ([checkpoints.md](checkpoints.md)).

**A cancelled job has no checkpoint.** Only a job that finishes all its steps saves one; a cancelled job pays for the
tokens it trained.

## Getting help

In the console, Help opens a request; a job's Get help button fills in the job. From code:
`client.support.create(subject=..., body=..., run_id=None)`, or `POST /v1/support` (`subject`, `body`, optional
`run_id`; at most 10 a day, [http-api.md](http-api.md)). Include the job or dataset id and what you expected. We reply
in the console and by email.
