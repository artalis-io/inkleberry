# Tool-use evaluation only

Keep this suite independent of other evaluations. Do not import their clients,
profiles, corpora, scorers or reference backends. All protocol, tool execution,
history, validation and orchestration stays here. The C worker uses installed
public headers/libraries only. Never change the engine to make a case pass.
Run `make -C eval/tool_use check`; model runs are explicit and guarded. Keep raw
model outputs and build artifacts outside Git; committed reports distinguish
mock, parser and actual model evidence. No shell/Python eval/network tools.
