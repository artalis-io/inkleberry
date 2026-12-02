# Serving application composition

`serve.c` is the production native server entry point. `serve_options.*` owns
application configuration/credential policy; `serve_log.*` owns the bounded log
sink. Worker/thread and service-supervision composition belongs here, outside
library/provider code. Protocol, lifecycle, model-tool and transport implementations
remain separate under `src/serving/` and use their existing public interfaces.

Build with `make serving-native`; configure and package using the existing
[serving guide](../../docs/serving-package.md). Executable names, environment
variables and deployment paths are unchanged. This directory contains no model,
credential or geographic/customer data. Embedding examples remain in `examples/`.
