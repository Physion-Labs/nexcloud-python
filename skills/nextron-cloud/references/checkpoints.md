# Checkpoints

## Download

The checkpoint is separate from training: it uploads after the job succeeds and stays for 30 days, so download it
when the weights are needed, not as part of every experiment.

```python
client.jobs.wait_checkpoint(job_id)          # returns at once if it is already uploaded
info = client.jobs.checkpoint(job_id)        # step, bytes, expires (unix time), files with links of up to 6 hours
client.jobs.download_checkpoint(job_id, f"checkpoints/{job_id}")
```

- Check free disk space against `info.bytes` first: 9 GB for `qwen3.5-4b`, 15-19 GB for the 7-9B models, about
  55 GB for a ~30B model and 72 GB for the 35B-A3B ones, about 250 GB for 120B, 600 GB and more for the largest.
- Every downloaded file's sha256 is checked against the checkpoint's list; a mismatch removes the file and raises.
- Files already complete are skipped and a partial file is resumed: if the download stops, run it again. A file is
  written as `.<name>.partial` and gets its name only once its sha256 matches.
- `include=["*.json", "*.jinja", "tokenizer*"]` (CLI `--include`, repeatable) downloads only matching files, e.g. the
  config and tokenizer without the weights. No matching file is an error, not an empty download.
- Kept **30 days** after its upload (`expires`); afterwards `checkpoint` raises 410. Links last 6 hours, less when the checkpoint expires sooner; call again for new ones.
- To remove it sooner, `jobs.delete_checkpoint(job_id)` (CLI `nexcloud jobs delete-checkpoint ID`) deletes it for
  good, permanently: it can no longer be downloaded, exported, served, resumed or trained from (410; an export 409, a
  resume 422). Copies already downloaded, or exported to Hugging Face or S3, are yours and stay. An RL run's named saves
  are not part of it and stay (serverless-rl.md).
  - 204 means the deletion was accepted: the checkpoint is unusable at once, and its files are erased in the
    background, retried until done. Asking again answers 204 again.
  - 409 is a refusal, and its message says which one: the job or run is not over yet; the checkpoint is still uploading
    (wait, then ask again); or a job, run or export uses it (the message names it; ask again once that is over).
- `checkpoint` answers 409 while it is still uploading (`job.checkpoint["status"] == "uploading"`); wait.

## Copy to Hugging Face or S3

NexCloud can copy the checkpoint straight to the owner's Hugging Face repo or S3 bucket, without downloading it
first. This is not `jobs.export` / `jobs export`, which save the job's record as a zip.

```bash
# token from HF_TOKEN; without it, a hidden prompt
nexcloud jobs export-checkpoint job_... --huggingface owner/name [--public] --wait
# keys from AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY; without them, hidden prompts
nexcloud jobs export-checkpoint job_... --s3 my-bucket --prefix runs/1/ [--region eu-west-1] [--endpoint-url https://...] --wait
nexcloud jobs checkpoint-exports job_...            # every copy of this checkpoint, with its state
nexcloud jobs wait-checkpoint-export job_... exp_...
```

```python
export = client.jobs.export_checkpoint_huggingface(job_id, "owner/name", token=os.environ["HF_TOKEN"])
export = client.jobs.export_checkpoint_s3(job_id, "my-bucket", prefix="runs/1/", access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                                          secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"])
export = client.jobs.wait_checkpoint_export(job_id, export.id)    # state "done" or "failed"; `error` says why
client.jobs.checkpoint_exports(job_id)                            # every copy, oldest first
```

- **Credentials:** a Hugging Face token that can write to the repo, or an access key pair that can write to the
  bucket. They are used for this one copy and never shown again. The SDK sends only what is passed to it. The CLI has
  no flag for them, so they stay out of shell history. Temporary AWS keys (with `AWS_SESSION_TOKEN`) do not work.
  Do not print, log or save the owner's token or keys, and do not ask for them in chat. The owner sets the variable.
- **Hugging Face:** the files go to the repo's root in one commit. A repo that does not exist is made, private unless
  `private=False` (`--public`).
- **S3:** each file goes to `prefix` + its name. `region` defaults to us-east-1. `endpoint_url` (https, a public
  address) is for an S3-compatible store.
- `state` goes `queued` → `copying` → `done` or `failed`. `bytes_done` of `bytes_total` shows progress. `files` lists
  each file written with its sha256, checked against the checkpoint's list.
- The copy runs on NexCloud's side, so the script does not have to stay open while it runs.
- One export of a checkpoint runs at a time, and an organisation has a limit on how many run at once: more is 429.
  Once the checkpoint is gone (30 days after its upload, or deleted with `delete_checkpoint`), it is 409.

## What it is

A Hugging Face model directory in bf16: `config.json`, `generation_config.json`, `model-*.safetensors` with
`model.safetensors.index.json`, the tokenizer files and `chat_template.jinja`. It loads wherever the base model loads,
with the same versions.

`qwen4-35b-a3b`'s is in the layout of Qwen's release (its `qwen4_moe` config, tokenizer code and `tiktoken.model`), so
it loads with the code that loads `Qwen/Qwen4-35B-A3B`. The release's `tokenizer-compat/` directory is not in it: copy
it from the base model if you need those files.

A LoRA job's checkpoint is the adapters alone by default on `qwen3.5-4b`, `qwen3.8-27b`, `muse-glimmer-30b`, `qwen3.6-35b-a3b`, `gemma-4-26b-a4b`,
`qwen3.8-next-180b`, `qwen4-35b-a3b` and `kimi-k3.1-pro`: peft's layout (`adapter_model.safetensors` and `adapter_config.json`, beside the tokenizer files), a
small fraction of the full model (`qwen3.5-4b` at rank 32: 150 MB). Load it on the base model with peft (below), or
merge it yourself. Set `lora_save: "merged"` to get the full model instead. On the other models a
LoRA checkpoint is the merged model unless `lora_save: "adapter"`. Inference runs and `from_job` work with either.

### Load a LoRA adapter

On the models in the table below, the adapter's layer names are those of the base model's Hugging Face release, so
build the base model with the class that loads that release. On the Qwen models `AutoModelForCausalLM` builds a text-only model whose layers are
named differently: peft then loads none of the adapter, only warns `Found missing adapter keys`, and the model answers
as the base model does. `adapter_config.json` names the base model by its directory name (`Qwen3.5-4B`), not its
Hugging Face id, so `AutoPeftModelForCausalLM` cannot find it: give the id yourself.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "checkpoints/job_...")   # no "missing adapter keys" warning
tokenizer = AutoTokenizer.from_pretrained("checkpoints/job_...")
inputs = tokenizer.apply_chat_template([{"role": "user", "content": "..."}], add_generation_prompt=True,
                                       enable_thinking=False, return_tensors="pt", return_dict=True)
output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

`model.merge_and_unload().save_pretrained("merged")` writes the merged model; copy the tokenizer files beside it.
The class per model, checked against each release's layer names with transformers 5.27 and peft 0.22:

| Model | Base model on Hugging Face | Class |
|---|---|---|
| `qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-9b-base` | `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-9B-Base` | `AutoModelForImageTextToText` |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | `AutoModelForImageTextToText` |
| `qwen3.6-35b-a3b`, `qwen3.5-35b-a3b-base` | `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.5-35B-A3B-Base` | `AutoModelForImageTextToText` |
| `qwen3.8-next-180b`, `qwen3.8-next-180b-256k` | `Qwen/Qwen3.8-Flash-Next` | `AutoModelForImageTextToText` |
| `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | `AutoModelForImageTextToText` |
| `muse-glimmer-30b` | `meta-models/Muse-Glimmer-30B` | `AutoModelForImageTextToText` |
| `gemma-4-26b-a4b` | `google/gemma-4-26B-A4B-it` | `AutoModelForImageTextToText` or `AutoModelForCausalLM` (both build the same model) |

Loading the adapters of `kimi-k3.1-pro`, `glm-5.3-flash`, `nemotron-3-super-120b`, `mimo-311b`, `minimax-m3.1-flash`
and `deepseek-v4.1-flash` with peft is not covered here, nor adapters trained with `train_experts`.

## Serve and evaluate

These commands take a full model directory: a full-parameter checkpoint, a LoRA checkpoint saved with
`lora_save: "merged"`, or an adapter merged as above. An adapter-only checkpoint has no `config.json`.

vLLM (needs GPUs that hold the model; a version that supports the base model):

```bash
vllm serve checkpoints/job_... --served-model-name ft --max-model-len 32768 --tensor-parallel-size 1
```

```python
from openai import OpenAI
llm = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = llm.chat.completions.create(
    model="ft", messages=[{"role": "user", "content": "..."}], temperature=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},   # match training, see below
)
```

- **Thinking mode:** jobs train in non-thinking mode (data.md). For models with a thinking switch (Qwen), serve with
  `enable_thinking: False` unless the training data had `<think>` reasoning; otherwise the model is prompted
  differently from how it was trained.
- **Compare against the base model** on the same held-out prompts, served the same way: that is the effect of the
  fine-tune. Use prompts that were not in the training data. `examples/compare_outputs.py` in the SDK's repository
  (https://github.com/Physion-Labs/nexcloud-python/blob/main/examples/compare_outputs.py, not in the installed package)
  does it: serve both models, then `python examples/compare_outputs.py data/val.jsonl --ft http://localhost:8000/v1
  --base http://localhost:8001/v1` writes both answers next to the reference and prints exact-match rates.
- Use the task's own metric (exact match, a test suite, a rubric scored by a judge model) on a fixed evaluation set,
  and report the score with the job's name and id.
- SGLang (`python -m sglang.launch_server --model-path checkpoints/job_...`) and transformers (`from_pretrained`
  with the class in the table above) work the same way.

No GPUs to serve it on: an inference run serves the job's model on NexCloud's GPUs for 7 days after training, if the
model lists `inference` in `client.models()[i].methods` ([inference.md](inference.md)). For a model without it, or
after the 7 days, say so to the owner; validation loss (`val_loss` in the job's metrics) is then the comparison
between runs.

## Upload a checkpoint to train from

Weights trained somewhere else, or downloaded from a job, can be where a job starts: upload the directory's
`.safetensors` files, then give the checkpoint's id as `from_job` ([training.md](training.md)).

```bash
nexcloud checkpoints upload ./my-model --model qwen3.8-27b       # -> ckpt_...
nexcloud jobs create --model qwen3.8-27b --dataset ds_... --param from_job=ckpt_... --yes
```

```python
checkpoint = client.checkpoints.upload("./my-model", model="qwen3.8-27b")
job = client.jobs.create(model="qwen3.8-27b", dataset_id=dataset.id, params={"from_job": checkpoint.id})
```

- **Full weights:** every tensor of the base model, same name and shape, in float32 or bfloat16. Quantized models or
  models with added tokens are refused, and the error names the tensors that differ.
- **PEFT LoRA adapter:** `adapter_config.json` (`peft_type: "LORA"`) and `adapter_model.safetensors` in float32,
  bfloat16 or float16, with adapter shapes matching the base model's linear layers. When a job starts with
  `from_job=ckpt_...`, the adapter is merged into the base weights before training begins, so you can continue with
  either full-parameter training (`train_type: "full"`) or another LoRA run (`train_type: "lora"`).
- Only the weights (and `adapter_config.json` for a LoRA adapter) are sent. Model config, tokenizer and chat template
  stay the base model's.
- For the models that list `from_job` (`nexcloud models`).
- A checkpoint is kept 30 days after its upload, five at a time, at no charge: `nexcloud checkpoints list`,
  `checkpoints delete ckpt_...`.
- An inference run does not serve an uploaded checkpoint; it serves a job that trained from one.

## Verifying a checkpoint

`download_checkpoint` already checks each file against the checkpoint's sha256 list. Independently of the download
links, `jobs.manifest(job_id)` (once the checkpoint is uploaded) returns the job's manifest, JSON with `files` (record
files) and `checkpoint` (checkpoint files), each `{name: sha256}`; its own sha256 is `job.manifest_sha256`.
