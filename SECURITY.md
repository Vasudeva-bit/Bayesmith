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
