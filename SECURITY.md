# Security

Report suspected vulnerabilities privately using GitHub's **Report a vulnerability**
option if available. If it is unavailable, ask the maintainer for a private
contact channel in a public issue without posting details of the vulnerability.
Include the version, operating system, affected command, impact and a minimal
reproduction using synthetic inputs. Remove keys, source code you cannot share
and private paths from logs.

Treat generated bundles as executable code. Review scripts, configuration,
benchmarks and build commands before running them, including before using
`check-harness`. Use a disposable workspace without credentials for unfamiliar
inputs. Process groups, timeouts and job limits do not isolate the filesystem,
network or environment.

Offline planning is the default. Review the endpoint and payload before approving
any model request. Inspect the brief, notes, provenance and reports before
sharing a bundle. They can contain sensitive information.

Use `--ask-key` to enter a key at a hidden terminal prompt. Prefix detection
is a local suggestion. Confirm the destination before approving a request.
Do not put credentials in command arguments, briefs, notes or source excerpts.
Gemini reads `GEMINI_API_KEY` with `GOOGLE_API_KEY` as a fallback. OpenAI
and Anthropic use `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` respectively.
Custom endpoints use `BAYESMITH_API_KEY` or a key entered with `--ask-key`.
Only send a credential to a service you trust to receive it.
Use `--prompt -` at a
terminal or a private brief file to avoid storing the prompt in shell history.
Enabling `--research` allows provider-generated searches outside the original
model request. Never enable it for confidential details. Web sources and
model-written rationale require review. The optimizer catalog accepts no model-defined methods.

Only `--target model` accepts benchmark code. A model can write arbitrary code
in this mode, including via offline JSON. Review source, compiler inputs,
project build scripts, dependencies and correctness checks before passing
`build --reviewed`. A project copy protects against ordinary in-tree builds.
Code running with your account can still access your files and network.
Use an isolated environment with no secrets or writable host mounts.
`--share-context` adds source excerpts and machine facts to an API request.
Check for embedded credentials and proprietary data before confirming.
Exporting an offline prompt with `--project` also includes excerpts.
