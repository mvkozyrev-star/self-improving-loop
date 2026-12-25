# Setup

## Without a GPU

Python 3.11 or newer is enough. No packages are needed for these:

```
python count_rounds.py
python run_loop.py --dry-run
python -c "from loop import selftest; selftest.main()"
python tests/dry_run_offline.py
```

These four talk to a small test server on your own machine and need `requests`:

```
python tests/dry_run_paths.py
python tests/dry_run_shrink.py
python tests/dry_run_selfupdate.py
python tests/dry_run_round_save.py
```

These three use a tiny random model on the CPU and need `torch`, `transformers`, `peft`, `trl`, `datasets`, `tokenizers` and `safetensors`:

```
python tests/make_tiny_model.py /tmp/tiny_model
python tests/dry_run_tiny.py /tmp/tiny_model
python tests/check_adapters.py /tmp/tiny_model
```

The tests write to `/tmp` and expect Linux or a Mac.

## With a GPU

The small model (Gemma 4 E4B) needs one GPU with 16 GB, like the free T4 in Google Colab. The 31B model needs two of them, like the free T4 x2 in Kaggle. Install Unsloth first, with its own [install guide](https://unsloth.ai/docs/get-started/install). The published runs used `transformers` 5.5.0. Then:

```
python run_loop.py --base e4b --run-name my_run
```

The model is downloaded from Hugging Face the first time. A round takes about 10 to 30 minutes on a T4. Everything is saved in `runs/`. The same run name carries on where it stopped.

```
python run_loop.py --run-name my_run --status
python run_loop.py --run-name my_run --answer 7 reject "no gain on new problems"
```

`run_loop.py` was written for this repository. The published runs were started from notebooks that made the same calls. It is tested with the stand-in model, but not yet on a GPU.

**Two warnings.** The model writes small Python programs and the loop runs them in a limited sandbox (no network, no files outside a scratch folder, time and memory limits). That is not strong protection, so use a machine you can throw away. The model can also ask for a web search while it plans a change. The search goes to DuckDuckGo or Wikipedia.

## The desk (optional)

My runs report to a small private web server, the "desk". It collects the reports, holds questions for the human, keeps the saved state between free sessions and can hand the loop newer code. The desk itself is not in this repository. `tests/mock_desk.py` shows every address the loop calls and what it expects back.

If you build your own, set two environment variables: `LOOP_DESK_URL` and `LOOP_TOKEN`. The loop installs newer code from that address after a hash check and a self-test, so point it only at a server that is yours. Without them the loop works offline.
