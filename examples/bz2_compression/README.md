# Tuning Python’s bz2 compression level with a local model

Bayesmith has no bz2 adapter. We sent an [English brief](brief.md) and
[API notes](notes.md) to Qwen running locally. The model supplied the
complete Python benchmark in [response.json](response.json). Bayesmith
generated the plan, evaluator, study runner and verification scripts.
The benchmark source is unchanged from the model response.

The objective is the compressed size of a fixed 1 MiB input consisting of
the byte values 0 through 255 repeated 4,096 times. Each measurement must
recover the original bytes exactly. The engineer specified a baseline of
level 1, the legal levels 1 through 9, Optuna TPE, three startup trials and
nine proposals. This tests benchmark generation and execution. It does
not test whether the model can choose an optimal search strategy.

## What happened

The fourth proposal was level 9. It produced **2,017 bytes**, down from
**10,042 bytes** at level 1. That is a 79.9% reduction in compressed size
on this highly repetitive input. The search measured six distinct levels
and skipped three duplicates. Level 9 won all five fresh comparisons and
also produced the smallest output in the subsequent sweep of all nine
levels. This small example makes the result easy to check. It does not
establish that TPE beats a simpler search.

## Reproduce the study without a model

Use an environment with Bayesmith 1.1.0 and Optuna. Run these commands
from a fresh directory. The example is included in the wheel.

```sh
python -m pip install 'optuna==5.0.0'
bayesmith example copy bz2_compression
study=outputs/bz2-replay
bayesmith generate --target model --backend optuna --local-only \
  --brief bz2_compression/brief.md --notes bz2_compression/notes.md \
  --llm-json bz2_compression/response.json --max-trials 9 --out "$study"
cat "$study"/{benchmark.py,PLAN.md,config.yaml,build.py}
```

Check the code and configuration yourself before running it. Generated Python
has your user permissions. Use a clean environment without credentials.

```sh
bayesmith build "$study" --reviewed
bayesmith run "$study"
bayesmith verify "$study" --pairs 5
bayesmith report "$study" --json
```

## Generate a new response

For the original live request we used
[Qwen3-4B-Instruct-2507 Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9)
with [llama.cpp b13565](https://github.com/ggml-org/llama.cpp/releases/tag/b13565).
The GGUF SHA-256 was
`3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`.
The server used temperature 0, seed 2026, an 8192-token context and one
inference slot. If you have the model and llama.cpp installed, start a server
in another terminal.

```sh
llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --alias Qwen3-4B-Instruct-2507-Q4_K_M --offline --no-ui \
  --host 127.0.0.1 --port 18642 --parallel 1 --ctx-size 8192 --temp 0 --seed 2026
```

Install the optional HTTP client with `python -m pip install httpx`. Review
the request before confirming. No cloud credentials are needed.

```sh
unset BAYESMITH_API_KEY
bayesmith generate --target model --provider openai-compatible \
  --endpoint http://127.0.0.1:18642/v1/chat/completions \
  --model Qwen3-4B-Instruct-2507-Q4_K_M --model-timeout 600 \
  --response-format schema --save-response --backend optuna --max-trials 9 \
  --brief bz2_compression/brief.md --notes bz2_compression/notes.md \
  --out outputs/bz2-live
```

New generations can differ. Check the bytes being compressed, the parameter
passed to the library and how the benchmark handles a failed round trip.
One draft replaced the requested sequence with a megabyte of zeros.
We clarified the input in the notes and regenerated the benchmark.
Earlier SciPy nearest-neighbor drafts also produced valid JSON with
incorrect distance and index checks. These errors show why the engineer
needs to review the generated source before building.

## Reading the evidence

[measurements.json](measurements.json) contains the original input, reply
and source digests, runtime versions, all proposals and five fresh pairs.
The regression tests pin the reviewed benchmark digest and inject a
corrupted decompression result to test the failure path.
After verification we also ran the unchanged benchmark once at every legal
level. The separate `independent_sweep_bytes` values let you compare the
search result with the best possible size for this small workload. Those
nine extra measurements were never supplied to Optuna.

Each successful proposal is the median of three subprocess measurements.
Duplicate proposals use a budget slot and skip the benchmark. Verification
remeasures the best nonbaseline level and level 1 in alternating order on
the same input. The size is deterministic. Repetition checks reproducibility
on this input and says nothing about different files or compression speed.
