# Optional qualification and diagnostic clients; no production source membership.
# Qualification-only public-tokenizer client; never linked into serving/runtime.
$(BUILD_DIR)/context-tokens$(EXE): test/context_tokens.c $(HOST_STATIC) $(BUILD_DIR)/libinkleberry-tools.a $(BUILD_DIR)/libinkleberry-serving-http.a $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/context_tokens.c $(BUILD_DIR)/libinkleberry-tools.a $(BUILD_DIR)/libinkleberry-serving-http.a $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: context-qualification-check
context-qualification-check:
	$(PYTHON) test/context_qualification.py
check: context-qualification-check

# Linux native qualification, linked only against the installed public provider.
.PHONY: prefill-cancel
prefill-cancel: $(BUILD_DIR)/config
	$(CC) $(CFLAGS) $(WARNFLAGS) -I$(PREFIX)/include -Itest test/prefill_cancel.c -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -linkleberry_backend -lpthread -o $(BUILD_DIR)/prefill-cancel
.PHONY: prefill-qualification-check
prefill-qualification-check:
	$(PYTHON) test/prefill_qualification.py
check: prefill-qualification-check

.PHONY: long-tools-qualification-check
long-tools-qualification-check:
	$(PYTHON) test/long_tools_qualification.py
	$(PYTHON) test/long_pi_qualification.py
check: long-tools-qualification-check
ifneq ($(IFN_WINDOWS),1)
.PHONY: context-counter-check
context-counter-check: $(BUILD_DIR)/context-tokens$(EXE) $(BUILD_DIR)/chat-fixture.json
	$(PYTHON) test/context_counter.py $(BUILD_DIR)/context-tokens$(EXE) $(BUILD_DIR)/chat-fixture.json
check: context-counter-check
endif

.PHONY: mixed-http-qualification-check
mixed-http-qualification-check:
	$(PYTHON) test/mixed_http_qualification.py
check: mixed-http-qualification-check

.PHONY: http-telemetry-check
http-telemetry-check:
	$(PYTHON) test/http_telemetry.py
check: http-telemetry-check

.PHONY: serving-benchmark-check
$(BUILD_DIR)/profile-export-test$(EXE): $(BUILD_DIR)/facade-benchmark.o test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$(BUILD_DIR)/facade-benchmark.o test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
serving-benchmark-check: $(BUILD_DIR)/profile-export-test$(EXE)
	$(PYTHON) test/serving_benchmark.py $(BUILD_DIR)/profile-export-test$(EXE)
check: serving-benchmark-check

$(BUILD_DIR)/phase-benchmark.o: test/phase_benchmark.c test/phase_observer.h $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/phase-benchmark$(EXE): $(BUILD_DIR)/phase-benchmark.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
$(BUILD_DIR)/phase-observer$(EXE): test/phase_observer.c test/phase_observer.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/phase_observer.c,$(LDFLAGS) $(LDLIBS),$@)
.PHONY: phase-observer-check
phase-observer-check: $(BUILD_DIR)/phase-observer$(EXE) $(BUILD_DIR)/phase-benchmark.o
	$(BUILD_DIR)/phase-observer$(EXE)
check: phase-observer-check
.PHONY: phase-benchmark-check
phase-benchmark-check:
	$(PYTHON) test/phase_benchmark.py
	$(PYTHON) test/precision_tradeoff.py
check: phase-benchmark-check

.PHONY: phase-reference-check
phase-reference-check:
	$(PYTHON) test/phase_reference.py
check: phase-reference-check

# Diagnostic AR precision controls; reuses the established isolated head replay.
$(BUILD_DIR)/precision-probe.o: test/precision_probe.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/precision-probe$(EXE): $(BUILD_DIR)/precision-probe.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/precision-probe.o

.PHONY: precision-probe-check
precision-probe-check:
	$(PYTHON) test/precision_probe.py
	$(PYTHON) test/head_replay.py
	$(PYTHON) test/layer_trace.py
	$(PYTHON) test/projection_reference.py
	$(PYTHON) test/quantization_diagnosis.py
check: precision-probe-check

# Test-only head substitution over frozen normalized states.
$(BUILD_DIR)/head-replay.o: test/head_replay.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/head-replay$(EXE): $(BUILD_DIR)/head-replay.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/head-replay.o

# Sparse layer traces reuse the existing test-only forward/prefill hooks.
$(BUILD_DIR)/layer-trace.o: test/layer_trace.c test/projection_capture.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/layer-trace$(EXE): $(BUILD_DIR)/layer-trace.o $(BUILD_DIR)/numerical-forward.o $(BUILD_DIR)/numerical-prefill.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/layer-trace.o

.PHONY: heldout-http-qualification-check
heldout-http-qualification-check:
	$(PYTHON) test/heldout_http_qualification.py
check: heldout-http-qualification-check

.PHONY: prefix-http-qualification-check
prefix-http-qualification-check:
	$(PYTHON) test/prefix_http_qualification.py
check: prefix-http-qualification-check

# First-projection BF16 intervention uses test-only taps; production archives unchanged.
$(BUILD_DIR)/projection-intervention.o: test/projection_intervention.c test/precision_probe.c test/projection_override.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/projection-intervention$(EXE): $(BUILD_DIR)/projection-intervention.o $(BUILD_DIR)/numerical-forward.o $(BUILD_DIR)/numerical-prefill.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
$(BUILD_DIR)/projection-override-test$(EXE): test/projection_override.c test/projection_override.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$(LDFLAGS) $(LDLIBS),$@)
.PHONY: projection-intervention-check
projection-intervention-check: $(BUILD_DIR)/projection-intervention.o $(BUILD_DIR)/projection-override-test$(EXE)
	$(BUILD_DIR)/projection-override-test$(EXE)
	$(PYTHON) test/projection_intervention.py
check: projection-intervention-check

# Diagnostic provider: public ABI/HTTP unchanged, private tap and native lifecycle only.
$(BUILD_DIR)/projection-provider.o: test/projection_provider.c test/projection_override.h test/projection_operands.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(PIC_FLAGS) $(HIDDEN_FLAGS) $(BACKEND_DEFS),$<,$@)
$(BUILD_DIR)/projection-runtime.o: src/engine/engine_runtime.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(PIC_FLAGS) $(HIDDEN_FLAGS) $(BACKEND_DEFS) -Difn_session_create=ifn_projection_base_create -Difn_session_destroy=ifn_projection_base_destroy,$<,$@)
$(BUILD_DIR)/projection-forward.o: src/engine/engine_forward.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(PIC_FLAGS) $(HIDDEN_FLAGS) $(BACKEND_DEFS) -DIFN_TEST_NUMERICS,$<,$@)
$(BUILD_DIR)/projection-prefill.o: src/engine/engine_prefill.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(PIC_FLAGS) $(HIDDEN_FLAGS) $(BACKEND_DEFS) -DIFN_TEST_NUMERICS,$<,$@)
$(BUILD_DIR)/libinkleberry-projection.so.1: $(filter-out $(BUILD_DIR)/backend-engine_runtime.o $(BUILD_DIR)/backend-engine_forward.o $(BUILD_DIR)/backend-engine_prefill.o,$(BACKEND_OBJ)) $(BUILD_DIR)/projection-provider.o $(BUILD_DIR)/projection-runtime.o $(BUILD_DIR)/projection-forward.o $(BUILD_DIR)/projection-prefill.o $(BACKEND_CUDA) $(PROVIDER_HOST) src/infer/infer.exports
	$(call ifn_shared,$(CXX),,$(filter %.o,$^),$(PROVIDER_FLAGS) $(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/projection-provider.o $(BUILD_DIR)/projection-runtime.o $(BUILD_DIR)/projection-forward.o $(BUILD_DIR)/projection-prefill.o
$(BUILD_DIR)/projection-provider-test$(EXE): test/projection_provider_lifecycle.c test/projection_provider.c test/projection_operands.h test/projection_override.h $(HOST_STATIC) $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: selective-qualification-check
selective-qualification-check: $(BUILD_DIR)/projection-provider-test$(EXE)
	$(PYTHON) test/selective_qualification.py $(BUILD_DIR)/projection-provider-test$(EXE)
check: selective-qualification-check

# First formal lifecycle: request-local cancellation versus the completion seal.
$(BUILD_DIR)/formal-cancel$(EXE): test/formal_cancel.c test/infer_mock.c src/infer/infer_request.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_cancel.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
$(BUILD_DIR)/formal-cancel-buggy$(EXE): test/formal_cancel.c test/infer_mock.c src/infer/infer_request.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_TEST_BUGGY_CANCEL,test/formal_cancel.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-cancel-data-check formal-cancel-check
formal-cancel-data-check: $(BUILD_DIR)/formal-cancel$(EXE) $(BUILD_DIR)/formal-cancel-buggy$(EXE)
	$(PYTHON) tools/formal/cancellation.py --driver $(BUILD_DIR)/formal-cancel$(EXE) --buggy $(BUILD_DIR)/formal-cancel-buggy$(EXE) --check
	$(PYTHON) test/formal_cancellation.py
formal-cancel-check: formal-cancel-data-check
	$(PYTHON) tools/formal/cancellation.py --driver $(BUILD_DIR)/formal-cancel$(EXE) --proofs
check: formal-cancel-data-check

ifneq ($(IFN_WINDOWS),1)
# Second formal lifecycle: serving retirement after cleanup, then generation reuse.
$(BUILD_DIR)/formal-retirement$(EXE): test/formal_retirement.c test/serving_provider.h src/serving/core.c $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,test/formal_retirement.c,$(THREAD_LIBS) $(LDFLAGS),$@)
.PHONY: formal-retirement-data-check formal-retirement-check
formal-retirement-data-check: $(BUILD_DIR)/formal-retirement$(EXE)
	$(PYTHON) tools/formal/retirement.py --driver $(BUILD_DIR)/formal-retirement$(EXE)
	$(PYTHON) test/formal_retirement.py --cc "$(CC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-retirement-check: formal-retirement-data-check serving-check
	$(PYTHON) tools/formal/retirement.py --driver $(BUILD_DIR)/formal-retirement$(EXE) --proofs
check: formal-retirement-data-check
endif

# Third formal lifecycle: coalesced notifications and clear/acquire/recheck.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-notify$(EXE): test/formal_notify.c test/serving_provider.h src/serving/core.c $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,test/formal_notify.c,$(THREAD_LIBS) $(LDFLAGS),$@)
.PHONY: formal-notify-data-check formal-notify-check
formal-notify-data-check: $(BUILD_DIR)/formal-notify$(EXE)
	$(PYTHON) tools/formal/notification.py --driver $(BUILD_DIR)/formal-notify$(EXE)
	$(BUILD_DIR)/formal-notify$(EXE)
	$(PYTHON) test/formal_notification.py --cc "$(CC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-notify-check: formal-notify-data-check
	$(PYTHON) tools/formal/notification.py --driver $(BUILD_DIR)/formal-notify$(EXE) --proofs
# Exercise the exact acknowledgement seam under both supported sanitizer modes.
.PHONY: formal-notify-sanitize formal-notify-thread-sanitize
formal-notify-sanitize: | $(BUILD_DIR)
	$(SAN_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Iinclude -fsanitize=address,undefined -fno-sanitize-recover=all test/formal_notify.c -pthread -o $(BUILD_DIR)/formal-notify-asan
	$(BUILD_DIR)/formal-notify-asan
formal-notify-thread-sanitize: | $(BUILD_DIR)
	$(SAN_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Iinclude -fsanitize=thread test/formal_notify.c -pthread -o $(BUILD_DIR)/formal-notify-tsan
	$(BUILD_DIR)/formal-notify-tsan
serving-sanitize: formal-notify-sanitize
serving-thread-sanitize: formal-notify-thread-sanitize
check: formal-notify-data-check
endif

# Fourth formal lifecycle: HTTP backpressure/write disposition and disconnect.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-http-flow$(EXE): test/formal_http_flow.c test/serving_provider.h src/serving/http/server.c $(BUILD_DIR)/serving-yyjson.o $(BUILD_DIR)/libinkleberry-serving.a $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude -Ivendor/yyjson,test/formal_http_flow.c $(BUILD_DIR)/serving-yyjson.o $(BUILD_DIR)/libinkleberry-serving.a,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-http-data-check formal-http-check
formal-http-data-check: $(BUILD_DIR)/formal-http-flow$(EXE)
	$(PYTHON) tools/formal/http_flow.py --driver $(BUILD_DIR)/formal-http-flow$(EXE)
	$(BUILD_DIR)/formal-http-flow$(EXE)
	$(PYTHON) test/formal_http_flow.py --cc "$(CC)" --build $(BUILD_DIR) --flags "$(CFLAGS) $(LDFLAGS)"
formal-http-check: formal-http-data-check
	$(PYTHON) tools/formal/http_flow.py --driver $(BUILD_DIR)/formal-http-flow$(EXE) --proofs
check: formal-http-data-check
serving-http-check: formal-http-data-check
endif

# Fifth formal lifecycle: shutdown, join and teardown ownership.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-shutdown$(EXE): test/formal_shutdown.c test/formal_http_flow.c test/serving_provider.h src/serving/http/server.c src/serving/core.c $(BUILD_DIR)/serving-yyjson.o $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude -Ivendor/yyjson,test/formal_shutdown.c $(BUILD_DIR)/serving-yyjson.o,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-shutdown-data-check formal-shutdown-check
formal-shutdown-data-check: $(BUILD_DIR)/formal-shutdown$(EXE)
	$(PYTHON) tools/formal/shutdown.py --driver $(BUILD_DIR)/formal-shutdown$(EXE)
	$(BUILD_DIR)/formal-shutdown$(EXE)
	$(PYTHON) test/formal_shutdown.py --cc "$(CC)" --build $(BUILD_DIR) --flags "$(CFLAGS) $(LDFLAGS)"
formal-shutdown-check: formal-shutdown-data-check
	$(PYTHON) tools/formal/shutdown.py --driver $(BUILD_DIR)/formal-shutdown$(EXE) --proofs
check: formal-shutdown-data-check
serving-http-check: formal-shutdown-data-check
endif

# Sixth lifecycle: actual composition-root startup and fail-closed ownership.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-startup$(EXE): apps/serve/serve_tokenizer.c apps/serve/serve_tokenizer.h test/formal_startup.c test/formal_http_flow.c test/serving_provider.h apps/serve/serve.c apps/serve/serve_options.c apps/serve/serve_profiles.c apps/serve/serve_options.h apps/serve/serve_log.c apps/serve/serve_log.h $(BUILD_DIR)/serving-yyjson.o $(BUILD_DIR)/libinkleberry-transport-keel.a $(BUILD_DIR)/libkeel.a $(BUILD_DIR)/libinkleberry-serving.a $(BUILD_DIR)/libinkleberry-tools.a $(HOST_STATIC)
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude -Ivendor/yyjson,test/formal_startup.c apps/serve/serve_options.c apps/serve/serve_profiles.c apps/serve/serve_log.c apps/serve/serve_tokenizer.c $(BUILD_DIR)/serving-yyjson.o $(BUILD_DIR)/libinkleberry-transport-keel.a $(BUILD_DIR)/libkeel.a $(BUILD_DIR)/libinkleberry-serving.a $(BUILD_DIR)/libinkleberry-tools.a $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS) $(if $(filter Linux,$(shell uname -s)),-ldl,),$@)
.PHONY: formal-startup-data-check formal-startup-check
formal-startup-data-check: $(BUILD_DIR)/formal-startup$(EXE)
	$(PYTHON) tools/formal/startup.py --driver $(BUILD_DIR)/formal-startup$(EXE)
	$(PYTHON) test/formal_startup.py --cc "$(CC)" --build $(BUILD_DIR) --host "$(HOST_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-startup-check: formal-startup-data-check
	$(PYTHON) tools/formal/startup.py --driver $(BUILD_DIR)/formal-startup$(EXE) --proofs
check: formal-startup-data-check
serving-http-check: formal-startup-data-check
endif

# Seventh lifecycle: queue admission, cancellation/expiry and worker handoff.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-admission$(EXE): test/formal_admission.c test/serving_provider.h src/serving/core.c $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,test/formal_admission.c,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-admission-data-check formal-admission-check
formal-admission-data-check: $(BUILD_DIR)/formal-admission$(EXE)
	$(PYTHON) tools/formal/admission.py --driver $(BUILD_DIR)/formal-admission$(EXE)
	$(BUILD_DIR)/formal-admission$(EXE)
	$(PYTHON) test/formal_admission.py --cc "$(CC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-admission-check: formal-admission-data-check
	$(PYTHON) tools/formal/admission.py --driver $(BUILD_DIR)/formal-admission$(EXE) --proofs
check: formal-admission-data-check
serving-http-check: formal-admission-data-check
endif

# Eighth lifecycle: provider prefix scope isolation and invalidation.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-prefix$(EXE): test/formal_prefix.c test/infer_mock.c src/infer/infer_request.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_prefix.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-prefix-data-check formal-prefix-check
formal-prefix-data-check: $(BUILD_DIR)/formal-prefix$(EXE)
	$(PYTHON) tools/formal/prefix.py --driver $(BUILD_DIR)/formal-prefix$(EXE)
	$(BUILD_DIR)/formal-prefix$(EXE)
	$(PYTHON) test/formal_prefix.py --cc "$(CC)" --host "$(HOST_STATIC)" --infer "$(INFER_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-prefix-check: formal-prefix-data-check
	$(PYTHON) tools/formal/prefix.py --driver $(BUILD_DIR)/formal-prefix$(EXE) --proofs
check: formal-prefix-data-check
serving-http-check: formal-prefix-data-check
endif

# Ninth lifecycle: provider handles and parent-child ownership.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-handles$(EXE): test/formal_handles.c test/formal_infer_fixture.h test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_handles.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-handles-data-check formal-handles-check
formal-handles-data-check: $(BUILD_DIR)/formal-handles$(EXE)
	$(PYTHON) tools/formal/handles.py --driver $(BUILD_DIR)/formal-handles$(EXE)
	$(BUILD_DIR)/formal-handles$(EXE)
	$(PYTHON) test/formal_handles.py --cc "$(CC)" --host "$(HOST_STATIC)" --infer "$(INFER_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-handles-check: formal-handles-data-check
	$(PYTHON) tools/formal/handles.py --driver $(BUILD_DIR)/formal-handles$(EXE) --proofs
check: formal-handles-data-check
serving-http-check: formal-handles-data-check
endif

# Tenth lifecycle: deferred preparation through the real public provider facade.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-preparation$(EXE): test/formal_preparation.c test/formal_infer_fixture.h test/infer_mock.c src/serving/core.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_preparation.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-preparation-data-check formal-preparation-check
formal-preparation-data-check: $(BUILD_DIR)/formal-preparation$(EXE)
	$(PYTHON) tools/formal/preparation.py --driver $(BUILD_DIR)/formal-preparation$(EXE)
	$(BUILD_DIR)/formal-preparation$(EXE)
	$(PYTHON) test/formal_preparation.py --cc "$(CC)" --host "$(HOST_STATIC)" --infer "$(INFER_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-preparation-check: formal-preparation-data-check
	$(PYTHON) tools/formal/preparation.py --driver $(BUILD_DIR)/formal-preparation$(EXE) --proofs
check: formal-preparation-data-check
serving-http-check: formal-preparation-data-check
endif

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-ring$(EXE): test/formal_ring.c test/serving_provider.h src/serving/core.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_ring.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-ring-data-check formal-ring-check
formal-ring-data-check: $(BUILD_DIR)/formal-ring$(EXE)
	$(PYTHON) tools/formal/ring.py --driver $(BUILD_DIR)/formal-ring$(EXE)
	$(BUILD_DIR)/formal-ring$(EXE)
	$(PYTHON) test/formal_ring.py --cc "$(CC)" --host "$(HOST_STATIC)" --infer "$(INFER_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-ring-check: formal-ring-data-check
	$(PYTHON) tools/formal/ring.py --driver $(BUILD_DIR)/formal-ring$(EXE) --proofs
check: formal-ring-data-check
serving-http-check: formal-ring-data-check
endif

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-budget$(EXE): test/formal_budget.c test/infer_mock.c src/infer/infer.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_budget.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-budget-data-check formal-budget-check
formal-budget-data-check: $(BUILD_DIR)/formal-budget$(EXE)
	$(PYTHON) tools/formal/budget.py --driver $(BUILD_DIR)/formal-budget$(EXE)
	$(BUILD_DIR)/formal-budget$(EXE)
	$(PYTHON) test/formal_budget.py --cc "$(CC)" --host "$(HOST_STATIC)" --infer "$(INFER_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-budget-check: formal-budget-data-check
	$(PYTHON) tools/formal/budget.py --driver $(BUILD_DIR)/formal-budget$(EXE) --proofs
check: formal-budget-data-check
serving-http-check: formal-budget-data-check
endif

.PHONY: service-recovery-qualification-check
service-recovery-qualification-check:
	$(PYTHON) test/service_qualification.py
check: service-recovery-qualification-check

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-stream$(EXE): test/formal_stream.c src/model/stream.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_stream.c $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-stream-data-check formal-stream-check
formal-stream-data-check: $(BUILD_DIR)/formal-stream$(EXE) $(BUILD_DIR)/stream-driver$(EXE)
	$(PYTHON) tools/formal/stream.py --driver $(BUILD_DIR)/formal-stream$(EXE)
	$(BUILD_DIR)/formal-stream$(EXE)
	$(PYTHON) test/formal_stream.py --cc "$(CC)" --host "$(HOST_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
	$(PYTHON) test/stream_cases.py $(BUILD_DIR)/stream-driver$(EXE)
formal-stream-check: formal-stream-data-check
	$(PYTHON) tools/formal/stream.py --driver $(BUILD_DIR)/formal-stream$(EXE) --proofs
check: formal-stream-data-check
serving-http-check: formal-stream-data-check
endif

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-extents$(EXE): test/formal_extents.c src/model/safetensors.c src/core/foundation.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_extents.c $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-extents-data-check formal-extents-check
formal-extents-data-check: $(BUILD_DIR)/formal-extents$(EXE)
	$(PYTHON) tools/formal/extents.py --driver $(BUILD_DIR)/formal-extents$(EXE)
	$(BUILD_DIR)/formal-extents$(EXE)
	$(PYTHON) test/formal_extents.py --cc "$(CC)" --host "$(HOST_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-extents-check: formal-extents-data-check
	$(PYTHON) tools/formal/extents.py --driver $(BUILD_DIR)/formal-extents$(EXE) --proofs
check: formal-extents-data-check
serving-http-check: formal-extents-data-check
endif

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-tools$(EXE): test/formal_tools.c test/tools_codec.h src/serving/tools/inkling.c $(BUILD_DIR)/serving-media.o $(BUILD_DIR)/serving-yyjson.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -Ivendor/yyjson,test/formal_tools.c $(BUILD_DIR)/serving-media.o $(BUILD_DIR)/serving-yyjson.o $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-tools-data-check formal-tools-check
formal-tools-data-check: $(BUILD_DIR)/formal-tools$(EXE) serving-tools-check
	$(PYTHON) tools/formal/tools.py --driver $(BUILD_DIR)/formal-tools$(EXE)
	$(BUILD_DIR)/formal-tools$(EXE)
	$(PYTHON) test/formal_tools.py --cc "$(CC)" --host "$(HOST_STATIC)" --json-object "$(BUILD_DIR)/serving-yyjson.o" --flags "$(CFLAGS) $(LDFLAGS)"
formal-tools-check: formal-tools-data-check
	$(PYTHON) tools/formal/tools.py --driver $(BUILD_DIR)/formal-tools$(EXE) --proofs
check: formal-tools-data-check
serving-http-check: formal-tools-data-check
endif

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-deadlines$(EXE): src/serving/transports/keel/deadline.h test/formal_deadlines.c test/serving_provider.h src/serving/core.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/formal_deadlines.c $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-deadlines-data-check formal-deadlines-check
formal-deadlines-data-check: $(BUILD_DIR)/formal-deadlines$(EXE) formal-admission-data-check formal-retirement-data-check
	$(PYTHON) tools/formal/deadlines.py --driver $(BUILD_DIR)/formal-deadlines$(EXE)
	$(PYTHON) test/formal_deadlines.py --cc "$(CC)" --host "$(HOST_STATIC)" --flags "$(CFLAGS) $(LDFLAGS)"
formal-deadlines-check: formal-deadlines-data-check
	$(PYTHON) tools/formal/deadlines.py --driver $(BUILD_DIR)/formal-deadlines$(EXE) --proofs
check: formal-deadlines-data-check
serving-http-check: formal-deadlines-data-check
endif

ifneq ($(IFN_WINDOWS),1)
.PHONY: formal-tooling-check
formal-tooling-check:
	$(PYTHON) test/formal_tooling.py --cc "$(CC)" --flags "$(CFLAGS) $(LDFLAGS)"
check: formal-tooling-check
serving-http-check: formal-tooling-check
endif

# B=2 feasibility only: no runtime/provider/serving source membership.
$(BUILD_DIR)/batch2-state$(EXE): test/batch2_state.c test/batch2_state.h test/batch2_activation.h $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC)
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/batch2_state.c $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
$(BUILD_DIR)/batch2-native.o: test/batch2_native.c test/batch2_state.h test/batch2_activation.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/batch2-native$(EXE): $(BUILD_DIR)/batch2-native.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
.PHONY: batch2-state-check
batch2-state-check: $(BUILD_DIR)/batch2-state$(EXE) $(BUILD_DIR)/batch2-native.o
	$(BUILD_DIR)/batch2-state$(EXE)
	$(PYTHON) test/batch2_report.py
	$(PYTHON) test/batch2_runner.py
	$(PYTHON) test/batch2_projection_reference.py
	$(PYTHON) test/batch2_mma_profile.py
	$(PYTHON) test/batch2_tasks.py
	$(PYTHON) test/mma_throughput.py
	$(PYTHON) test/batch_widths.py
	$(PYTHON) test/mma_long.py
	$(PYTHON) test/moe_profile.py
	$(PYTHON) test/grouped_moe.py
	$(PYTHON) test/batch2_profile.py
	$(PYTHON) test/forward_phases.py
check: batch2-state-check

# Toolkit-only profiling variant. No instrumentation enters normal builds.
$(BUILD_DIR)/batch2-profile.o: test/batch2_native.c test/batch2_state.h test/batch2_activation.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH2_PROFILE -I$(CUDA_ROOT)/include,$<,$@)
$(BUILD_DIR)/batch2-profile$(EXE): $(BUILD_DIR)/batch2-profile.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)

# Route diagnostics use the existing numeric taps, separately from timing traces.
$(BUILD_DIR)/batch2-route.o: test/batch2_native.c test/batch2_state.h test/batch2_activation.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH2_PROFILE -DIFN_BATCH2_ROUTE_TRACE -I$(CUDA_ROOT)/include,$<,$@)
$(BUILD_DIR)/batch2-route$(EXE): $(BUILD_DIR)/batch2-route.o $(BUILD_DIR)/numerical-forward.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)

ifneq ($(IFN_WINDOWS),1)
.PHONY: forward-trace-check
forward-trace-check: $(HOST_STATIC)
	$(PYTHON) test/forward_trace.py --cc "$(CC)" --flags="$(CFLAGS)" --ldflags="$(LDFLAGS)" --host "$(HOST_STATIC)"
check: forward-trace-check
endif

# Test-only per-token observer; normal benchmark and runtime behavior are unchanged.
$(BUILD_DIR)/singleton-observer.o: test/native_benchmark.c test/benchmark_prompts.h $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BENCH_TIMESTAMPS,$<,$@)
$(BUILD_DIR)/singleton-observer$(EXE): $(BUILD_DIR)/singleton-observer.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/singleton-observer.o

# Internal exact-arithmetic candidate: no production archive or kernel changes.
$(BUILD_DIR)/batch2-exact-native.o: test/batch2_native.c test/batch2_state.h test/batch2_activation.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH2_EXACT_DENSE,$<,$@)
$(BUILD_DIR)/batch2-exact-kernels.o: test/batch2_exact_dense.cu cuda/kernels_gemv.cu $(CUDA_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(CUDAFLAGS) $(CUDA_TARGET_FLAGS) -Isrc -c $< -o $@
$(BUILD_DIR)/batch2-exact-native$(EXE): $(BUILD_DIR)/batch2-exact-native.o $(BUILD_DIR)/batch2-exact-kernels.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)

# Long-budget task qualification only; production and 96-token benchmark unchanged.
$(BUILD_DIR)/batch2-tasks.o: test/batch2_native.c test/batch2_tasks.h test/batch2_activation.h test/batch2_state.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH2_TASKS,$<,$@)
$(BUILD_DIR)/batch2-tasks$(EXE): $(BUILD_DIR)/batch2-tasks.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)

# Fixed-width research clients; same eight requests at B2/B4/B8, no runtime changes.
define IFN_BATCH_QUEUE_RULE
$(BUILD_DIR)/batch-queue-$(1).o: test/batch2_native.c test/batch2_activation.h test/batch2_token_clock.h test/batch2_state.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH_QUEUE,$$<,$$@)
$(BUILD_DIR)/batch-queue-$(1)$(EXE): $(BUILD_DIR)/batch-queue-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
$(BUILD_DIR)/batch-state-$(1)$(EXE): test/batch2_state.c test/batch2_state.h test/batch2_activation.h $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC)
	$$(call ifn_program,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1),test/batch2_state.c $$(BUILD_DIR)/engine_layout.o $$(BUILD_DIR)/engine_bind.o $$(HOST_STATIC),$$(LDFLAGS) $$(LDLIBS),$$@)
endef
$(foreach width,2 4 8,$(eval $(call IFN_BATCH_QUEUE_RULE,$(width))))
.PHONY: batch-width-check
batch-width-check: $(foreach width,2 4 8,$(BUILD_DIR)/batch-state-$(width)$(EXE) $(BUILD_DIR)/batch-queue-$(width).o)
	$(foreach width,2 4 8,$(BUILD_DIR)/batch-state-$(width)$(EXE) &&) true
check: batch-width-check

$(BUILD_DIR)/batch2-tasks.o: test/batch2_token_clock.h

# Long-output state/task research; separate binary, no serving policy changes.
define IFN_BATCH_LONG_RULE
$(BUILD_DIR)/batch-long-$(1).o: test/batch2_native.c test/batch2_tasks.h test/batch2_token_clock.h test/batch2_activation.h test/batch2_state.h test/batch2_diagnostics.h test/benchmark_prompts.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH2_TASKS -DIFN_BATCH_LONG,$$<,$$@)
$(BUILD_DIR)/batch-long-$(1)$(EXE): $(BUILD_DIR)/batch-long-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(foreach width,2 4,$(eval $(call IFN_BATCH_LONG_RULE,$(width))))
check: $(BUILD_DIR)/batch-long-2.o $(BUILD_DIR)/batch-long-4.o

# Optional toolkit-only observers of the frozen long-output B4 path.
define IFN_MOE_OBSERVER_RULE
$(BUILD_DIR)/moe-$(1).o: test/batch2_native.c test/moe_observer.h test/batch2_tasks.h test/batch2_activation.h test/batch2_token_clock.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -I$$(CUDA_ROOT)/include -DIFN_BATCH_LANES=4 -DIFN_BATCH2_TASKS -DIFN_BATCH_LONG -DIFN_MOE_OBSERVER $(2),$$<,$$@)
$(BUILD_DIR)/moe-$(1)$(EXE): $(BUILD_DIR)/moe-$(1).o $(3) $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(eval $(call IFN_MOE_OBSERVER_RULE,timing,,))
$(eval $(call IFN_MOE_OBSERVER_RULE,routing,-DIFN_MOE_ROUTING -DIFN_TEST_NUMERICS,$(BUILD_DIR)/numerical-forward.o))

# Existing-kernel MoE feasibility, kept separate from frozen benchmark targets.
define IFN_MOE_GROUP_RULE
$(BUILD_DIR)/moe-group-$(1).o: test/batch2_native.c test/moe_grouped.h test/batch2_activation.h test/batch2_token_clock.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_MOE_PROBE,$$<,$$@)
$(BUILD_DIR)/moe-group-$(1)$(EXE): $(BUILD_DIR)/moe-group-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(foreach width,2 4,$(eval $(call IFN_MOE_GROUP_RULE,$(width))))
check: $(BUILD_DIR)/moe-group-2.o $(BUILD_DIR)/moe-group-4.o

# Matched old-MMA / grouped-expert / old-MMA timing, probes excluded.
define IFN_MOE_BENCH_RULE
$(BUILD_DIR)/moe-bench-$(1).o: test/batch2_native.c test/moe_grouped.h test/batch2_activation.h test/batch2_token_clock.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_MOE_BENCH,$$<,$$@)
$(BUILD_DIR)/moe-bench-$(1)$(EXE): $(BUILD_DIR)/moe-bench-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(foreach width,2 4,$(eval $(call IFN_MOE_BENCH_RULE,$(width))))
check: $(BUILD_DIR)/moe-bench-2.o $(BUILD_DIR)/moe-bench-4.o

define IFN_MOE_LONG_RULE
$(BUILD_DIR)/moe-long-$(1).o: test/batch2_native.c test/moe_grouped.h test/batch2_tasks.h test/batch2_activation.h test/batch2_token_clock.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH2_TASKS -DIFN_BATCH_LONG -DIFN_BATCH_MOE -DIFN_BATCH_MOE_PROBE,$$<,$$@)
$(BUILD_DIR)/moe-long-$(1)$(EXE): $(BUILD_DIR)/moe-long-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(foreach width,2 4,$(eval $(call IFN_MOE_LONG_RULE,$(width))))
check: $(BUILD_DIR)/moe-long-2.o $(BUILD_DIR)/moe-long-4.o

# Same bounded observer, now exercising existing grouped experts (no probes).
$(eval $(call IFN_MOE_OBSERVER_RULE,group-timing,-DIFN_BATCH_MOE,))
$(BUILD_DIR)/moe-group-timing.o: test/moe_grouped.h

# Explicit precision control, separate from the qualified production configuration.
$(BUILD_DIR)/reference-control.o: test/reference_control.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/reference-control$(EXE): $(BUILD_DIR)/reference-control.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/reference-control.o

.PHONY: independent-reference-check
independent-reference-check:
	$(PYTHON) test/reference_logits.py
	$(PYTHON) test/reference_comparison.py
check: independent-reference-check

# Opt-in cohort capture; released singleton kernels/graphs remain unchanged.
define IFN_COHORT_GRAPH_RULE
$(BUILD_DIR)/cohort-graph-$(1).o: test/batch2_native.c test/cohort_graph.h test/moe_grouped.h test/batch2_activation.h test/batch2_token_clock.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_MOE_BENCH -DIFN_BATCH_GRAPH,$$<,$$@)
$(BUILD_DIR)/cohort-graph-$(1)$(EXE): $(BUILD_DIR)/cohort-graph-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(foreach width,2 4,$(eval $(call IFN_COHORT_GRAPH_RULE,$(width))))
$(BUILD_DIR)/cohort-graph-test$(EXE): test/cohort_graph.c test/cohort_graph.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS),$<,$(LDFLAGS),$@)
.PHONY: cohort-graph-check
cohort-graph-check: $(BUILD_DIR)/cohort-graph-test$(EXE) $(BUILD_DIR)/cohort-graph-2.o $(BUILD_DIR)/cohort-graph-4.o
	$(BUILD_DIR)/cohort-graph-test$(EXE)
	$(PYTHON) test/cohort_graph.py
check: cohort-graph-check

# Complete natural EOS/cancellation qualification with the frozen long corpus.
define IFN_COHORT_GRAPH_LONG_RULE
$(BUILD_DIR)/cohort-graph-long-$(1).o: test/batch2_native.c test/cohort_graph.h test/moe_grouped.h test/batch2_tasks.h test/batch2_activation.h test/batch2_token_clock.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=$(1) -DIFN_BATCH2_TASKS -DIFN_BATCH_LONG -DIFN_BATCH_MOE -DIFN_BATCH_MOE_BENCH -DIFN_BATCH_GRAPH,$$<,$$@)
$(BUILD_DIR)/cohort-graph-long-$(1)$(EXE): $(BUILD_DIR)/cohort-graph-long-$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
endef
$(foreach width,2 4,$(eval $(call IFN_COHORT_GRAPH_LONG_RULE,$(width))))
check: $(BUILD_DIR)/cohort-graph-long-2.o $(BUILD_DIR)/cohort-graph-long-4.o

.PHONY: cohort-graph-sanitize
cohort-graph-sanitize: $(BUILD_DIR)/config
	$(SAN_CC) -O1 -g -std=c11 -fsanitize=address,undefined -fno-sanitize-recover=all test/cohort_graph.c -o $(BUILD_DIR)/cohort-graph-sanitize$(EXE)
	$(BUILD_DIR)/cohort-graph-sanitize$(EXE)
sanitize: cohort-graph-sanitize

# First B2 one-proposal frontier: private temporal verification, no learned draft claim.
$(BUILD_DIR)/batch-spec.o: test/batch2_native.c test/batch_spec.h test/batch_spec_policy.h test/batch2_activation.h test/moe_grouped.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH_LANES=2 -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_SPEC,$<,$@)
$(BUILD_DIR)/batch-spec$(EXE): $(BUILD_DIR)/batch-spec.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
$(BUILD_DIR)/batch-spec-policy$(EXE): test/batch_spec_policy.c test/batch_spec_policy.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS),$<,$(LDFLAGS),$@)
.PHONY: batch-spec-check
batch-spec-check: $(BUILD_DIR)/batch-spec.o $(BUILD_DIR)/batch-spec-policy$(EXE)
	$(BUILD_DIR)/batch-spec-policy$(EXE)
	$(PYTHON) test/batch_spec.py
	$(PYTHON) test/batch_spec_timing.py
check: batch-spec-check

.PHONY: batch-spec-policy-sanitize
batch-spec-policy-sanitize: $(BUILD_DIR)/config
	$(SAN_CC) -O1 -g -std=c11 -fsanitize=address,undefined -fno-sanitize-recover=all test/batch_spec_policy.c -o $(BUILD_DIR)/batch-spec-policy-sanitize$(EXE)
	$(BUILD_DIR)/batch-spec-policy-sanitize$(EXE)
sanitize: batch-spec-policy-sanitize

$(BUILD_DIR)/batch-spec-mtp.o: test/batch2_native.c test/batch_spec.h test/batch_spec_policy.h test/batch_mtp_state.h test/batch2_activation.h test/moe_grouped.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH_LANES=2 -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_SPEC -DIFN_BATCH_MTP,$<,$@)
$(BUILD_DIR)/batch-spec-mtp$(EXE): $(BUILD_DIR)/batch-spec-mtp.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/batch-spec-mtp.o

$(BUILD_DIR)/batch-mtp-state$(EXE): test/batch_mtp_state.c test/batch_mtp_state.h test/batch2_state.h $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/batch_mtp_state.c $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: batch-mtp-state-check
batch-mtp-state-check: $(BUILD_DIR)/batch-mtp-state$(EXE)
	$(BUILD_DIR)/batch-mtp-state$(EXE)
check: batch-mtp-state-check

# Frozen long-output corpus; same private speculative executor and kernel mathematics.
$(BUILD_DIR)/batch-spec-long.o: test/batch2_native.c test/batch_spec.h test/batch_spec_policy.h test/batch_mtp_state.h test/batch2_tasks.h test/batch2_activation.h test/moe_grouped.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH_LANES=2 -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_SPEC -DIFN_BATCH_MTP -DIFN_BATCH_LONG -DIFN_BATCH2_TASKS,$<,$@)
$(BUILD_DIR)/batch-spec-long$(EXE): $(BUILD_DIR)/batch-spec-long.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/batch-spec-long.o

# Read-only diagnostic of the blocked long speculative gate; never a timing target.
$(BUILD_DIR)/batch-spec-trace.o: test/batch2_native.c test/batch_spec_trace.h test/batch_spec.h test/batch_mtp_state.h test/batch2_activation.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -DIFN_BATCH_LANES=2 -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_SPEC -DIFN_BATCH_MTP -DIFN_BATCH_LONG -DIFN_BATCH2_TASKS -DIFN_BATCH_SPEC_TRACE -DIFN_TEST_NUMERICS,$<,$@)
$(BUILD_DIR)/batch-spec-trace$(EXE): $(BUILD_DIR)/batch-spec-trace.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: spec-trace-check
.PHONY: spec-trace-check
spec-trace-check: $(BUILD_DIR)/batch-spec-trace.o
	$(PYTHON) test/spec_trace.py

# AR-compatible per-temporal-row attention experiment, existing CUDA kernels.
define IFN_SPEC_ROW_RULE
$(BUILD_DIR)/batch-spec-row$(1).o: test/batch2_native.c test/batch_spec.h test/batch_spec_attention.h test/batch_mtp_state.h test/batch2_tasks.h test/batch2_activation.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=2 -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_SPEC -DIFN_BATCH_MTP -DIFN_BATCH_SPEC_ROW_ATTN $(2),$$<,$$@)
$(BUILD_DIR)/batch-spec-row$(1)$(EXE): $(BUILD_DIR)/batch-spec-row$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
check: $(BUILD_DIR)/batch-spec-row$(1).o
endef
$(eval $(call IFN_SPEC_ROW_RULE,,))
$(eval $(call IFN_SPEC_ROW_RULE,-long,-DIFN_BATCH_LONG -DIFN_BATCH2_TASKS))

# Fixed B2 speculative target/head graphs; draft and verification remain eager.
define IFN_SPEC_GRAPH_RULE
$(BUILD_DIR)/batch-spec-graph$(1).o: test/batch2_native.c test/batch_spec.h test/batch_spec_attention.h test/cohort_graph.h test/batch_mtp_state.h test/batch2_tasks.h test/batch2_activation.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$$(call ifn_compile,$$(CC),$$(CPPFLAGS) $$(CFLAGS) $$(WARNFLAGS) -DIFN_BATCH_LANES=2 -DIFN_BATCH_QUEUE -DIFN_BATCH_MOE -DIFN_BATCH_SPEC -DIFN_BATCH_MTP -DIFN_BATCH_SPEC_ROW_ATTN -DIFN_BATCH_SPEC_GRAPH $(2),$$<,$$@)
$(BUILD_DIR)/batch-spec-graph$(1)$(EXE): $(BUILD_DIR)/batch-spec-graph$(1).o $(GPU_STATIC) $(HOST_STATIC)
	$$(call ifn_program,$$(CXX),,$$^,$$(CUDA_LIBS) $$(LDFLAGS),$$@)
check: $(BUILD_DIR)/batch-spec-graph$(1).o
endef
$(eval $(call IFN_SPEC_GRAPH_RULE,,))
$(eval $(call IFN_SPEC_GRAPH_RULE,-long,-DIFN_BATCH_LONG -DIFN_BATCH2_TASKS))
$(BUILD_DIR)/spec-graph-owner$(EXE): test/cohort_graph.c test/cohort_graph.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -DIFN_BATCH_LANES=2,$<,$(LDFLAGS) $(LDLIBS),$@)
.PHONY: spec-graph-owner-check
spec-graph-owner-check: $(BUILD_DIR)/spec-graph-owner$(EXE)
	$(BUILD_DIR)/spec-graph-owner$(EXE)
check: spec-graph-owner-check
.PHONY: spec-graph-owner-sanitize
spec-graph-owner-sanitize: $(BUILD_DIR)/config
	$(SAN_CC) -O1 -g -std=c11 -fsanitize=address,undefined -fno-sanitize-recover=all -DIFN_BATCH_LANES=2 test/cohort_graph.c -o $(BUILD_DIR)/spec-graph-owner-sanitize$(EXE)
	$(BUILD_DIR)/spec-graph-owner-sanitize$(EXE)
sanitize: spec-graph-owner-sanitize

# Compile the adapter without the engine or model include directories.
$(BUILD_DIR)/synthetic-executor.o: test/synthetic_executor.c test/synthetic_executor.h src/infer/infer_executor.h $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(filter-out $(PRIVATE_CPPFLAGS),$(CPPFLAGS)) -Isrc/infer $(CFLAGS) $(WARNFLAGS),$<,$@)

$(BUILD_DIR)/architecture-client.o: test/architecture_conformance.c test/synthetic_provider.h $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(filter-out $(PRIVATE_CPPFLAGS),$(CPPFLAGS)) $(CFLAGS) $(WARNFLAGS),$<,$@)

IFN_CONFORMANCE_FLAGS = $(filter-out $(PRIVATE_CPPFLAGS),$(CPPFLAGS)) -Isrc/infer -Isrc/core -Isrc/platform -DIFN_INFER_COMMON_ONLY
IFN_CONFORMANCE_SOURCES = test/synthetic_provider.c src/infer/infer.c src/infer/infer_lifecycle.c src/infer/infer_request.c src/core/foundation.c src/platform/host_clock.c src/platform/host_posix.c src/platform/host_win.c
$(BUILD_DIR)/architecture-conformance$(EXE): $(IFN_CONFORMANCE_SOURCES) $(BUILD_DIR)/architecture-client.o $(BUILD_DIR)/synthetic-executor.o $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(IFN_CONFORMANCE_FLAGS) $(CFLAGS) $(WARNFLAGS),$(IFN_CONFORMANCE_SOURCES) $(BUILD_DIR)/architecture-client.o $(BUILD_DIR)/synthetic-executor.o,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: architecture-conformance-check
architecture-conformance-check: $(BUILD_DIR)/architecture-conformance$(EXE)
	$(BUILD_DIR)/architecture-conformance$(EXE)
check: architecture-conformance-check

ifneq ($(IFN_WINDOWS),1)
.PHONY: keel-backend-check
keel-backend-check:
	$(PYTHON) test/keel_backend.py '$(MAKE)' '$(AR)' '$(CC)'
check: keel-backend-check

# Same CLI, worker and HTTP stack. Only the linked profile table and loaded provider differ.
IFN_COMPOSITION_HOST = apps/serve/serve.c apps/serve/serve_options.c apps/serve/serve_log.c test/synthetic_profiles.c
IFN_COMPOSITION_LIBS = $(BUILD_DIR)/libinkleberry-serving-http.a $(BUILD_DIR)/libinkleberry-transport-keel.a $(BUILD_DIR)/libkeel.a $(BUILD_DIR)/libinkleberry-serving.a
IFN_COMPOSITION_PROVIDER = $(IFN_CONFORMANCE_SOURCES) test/synthetic_executor.c test/synthetic_module.c
$(BUILD_DIR)/composition-host: $(IFN_COMPOSITION_HOST) apps/serve/serve_options.h apps/serve/serve_log.h apps/serve/serve_tokenizer.h include/ifn_version.h $(IFN_COMPOSITION_LIBS)
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,$(IFN_COMPOSITION_HOST) $(IFN_COMPOSITION_LIBS),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS) $(if $(filter Linux,$(shell uname -s)),-ldl,),$@)
$(BUILD_DIR)/composition-provider.so: $(IFN_COMPOSITION_PROVIDER) test/synthetic_provider.h test/synthetic_executor.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(CC) $(IFN_CONFORMANCE_FLAGS) $(CFLAGS) $(WARNFLAGS) -fPIC -fvisibility=hidden $(PLAIN_SHARED_FLAGS) $(IFN_COMPOSITION_PROVIDER) $(THREAD_LIBS) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/synthetic-backpressure: $(IFN_CONFORMANCE_SOURCES) test/synthetic_executor.c test/synthetic_backpressure.c test/synthetic_provider.h test/synthetic_executor.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/libinkleberry-serving.a
	$(call ifn_program,$(CC),$(IFN_CONFORMANCE_FLAGS) $(CFLAGS) $(WARNFLAGS),$(IFN_CONFORMANCE_SOURCES) test/synthetic_executor.c test/synthetic_backpressure.c $(BUILD_DIR)/libinkleberry-serving.a,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: provider-composition-check
provider-composition-check: $(BUILD_DIR)/synthetic-backpressure $(BUILD_DIR)/composition-host $(BUILD_DIR)/composition-provider.so serving-native
	$(BUILD_DIR)/synthetic-backpressure
	$(PYTHON) test/provider_composition.py $(BUILD_DIR)/composition-host $(BUILD_DIR)/composition-provider.so $(BUILD_DIR)/inkleberry-serve$(EXE)
service-package-check: provider-composition-check
endif

$(BUILD_DIR)/device-backend-test$(EXE): test/device_backend.c $(BUILD_DIR)/device_cuda.o $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/device_backend.c $(BUILD_DIR)/device_cuda.o,$(LDFLAGS),$@)
.PHONY: device-backend-check
device-backend-check: $(BUILD_DIR)/device-backend-test$(EXE)
	$(BUILD_DIR)/device-backend-test$(EXE)
check: device-backend-check

# M1 internal executor ownership; a CPU double does not qualify GPU numerics.
$(BUILD_DIR)/batch-executor$(EXE): test/batch_executor.c test/mock_gpu.h $(BUILD_DIR)/engine_batch.o $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/batch_executor.c $(BUILD_DIR)/engine_batch.o $(BUILD_DIR)/engine_layout.o $(BUILD_DIR)/engine_bind.o $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: batch-executor-check
batch-executor-check: $(BUILD_DIR)/batch-executor$(EXE) $(BUILD_DIR)/engine_batch_forward.o
	$(BUILD_DIR)/batch-executor$(EXE)
	$(PYTHON) test/batch_executor_report.py
check: batch-executor-check
$(BUILD_DIR)/batch-executor-native.o: test/batch_executor_native.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/batch-executor-native$(EXE): $(BUILD_DIR)/batch-executor-native.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/batch-executor-native.o
.PHONY: formal-cohort-check
formal-cohort-check:
	$(PYTHON) tools/formal/retirement.py --cohort --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-cohort-proof)

$(BUILD_DIR)/infer-batch-test$(EXE): test/infer_batch.c test/formal_infer_fixture.h test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/infer_batch.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: infer-batch-check
infer-batch-check: $(BUILD_DIR)/infer-batch-test$(EXE) $(BUILD_DIR)/chat-fixture.json
	$(BUILD_DIR)/infer-batch-test$(EXE) $(BUILD_DIR)/chat-fixture.json
check: infer-batch-check

$(BUILD_DIR)/infer-batch-consumer$(EXE): test/infer_batch_consumer.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/infer_batch_consumer.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
$(BUILD_DIR)/infer-batch-consumer-cpp.o: test/infer_batch_consumer.c $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CXX),$(CXX_WARNFLAGS) -Iinclude $(CXX_LANGUAGE),test/infer_batch_consumer.c,$@)
$(BUILD_DIR)/infer-batch-consumer-cpp$(EXE): $(BUILD_DIR)/infer-batch-consumer-cpp.o $(BUILD_DIR)/infer-mock.pic.o $(INFER_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CC),,$^,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: infer-batch-consumer-check
infer-batch-consumer-check: DESTDIR = $(CURDIR)/$(BUILD_DIR)/stage
infer-batch-consumer-check: PREFIX = /usr/local
infer-batch-consumer-check: install $(BUILD_DIR)/infer-mock.pic.o $(BUILD_DIR)/inkling-test$(EXE) $(BUILD_DIR)/weights-test$(EXE) $(BUILD_DIR)/infer-test$(EXE) $(BUILD_DIR)/chat-fixture.json
	$(call ifn_compile,$(CC),$(CFLAGS) $(WARNFLAGS) -I$(BUILD_DIR)/stage/usr/local/include,test/infer_batch_consumer.c,$(BUILD_DIR)/infer-batch-installed.o)
	$(call ifn_program,$(CC),,$(BUILD_DIR)/infer-batch-installed.o $(BUILD_DIR)/infer-mock.pic.o $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(INFER_STATIC)) $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(HOST_STATIC)),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$(BUILD_DIR)/infer-batch-installed$(EXE))
	$(call ifn_compile,$(CXX),$(CXX_WARNFLAGS) -I$(BUILD_DIR)/stage/usr/local/include $(CXX_LANGUAGE),test/infer_batch_consumer.c,$(BUILD_DIR)/infer-batch-installed-cpp.o)
	$(call ifn_program,$(CC),,$(BUILD_DIR)/infer-batch-installed-cpp.o $(BUILD_DIR)/infer-mock.pic.o $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(INFER_STATIC)) $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(HOST_STATIC)),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$(BUILD_DIR)/infer-batch-installed-cpp$(EXE))
	$(PYTHON) test/inkling_cases.py $(BUILD_DIR)/inkling-test$(EXE) ./$(CLI) $(BUILD_DIR)/weights-test$(EXE) $(BUILD_DIR)/infer-test$(EXE) $(BUILD_DIR)/chat-fixture.json $(BUILD_DIR)/infer-batch-installed$(EXE) $(BUILD_DIR)/infer-batch-installed-cpp$(EXE)
install-check: infer-batch-consumer-check

.PHONY: formal-provider-cohort-check
formal-provider-cohort-check:
	$(PYTHON) tools/formal/retirement.py --provider --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-provider-cohort-proof)

$(BUILD_DIR)/infer-batch-native.o: test/infer_batch_native.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),test/infer_batch_native.c,$@)
$(BUILD_DIR)/infer-batch-native$(EXE): $(BUILD_DIR)/infer-batch-native.o $(INFER_STATIC) $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/infer-batch-native.o

$(BUILD_DIR)/infer-batch-native-shared$(EXE): $(BUILD_DIR)/infer-batch-native.o $(PROVIDER) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^ $(RPATH_ROOT),$(CUDA_LIBS) $(LDFLAGS),$@)

ifneq ($(IFN_WINDOWS),1)

$(BUILD_DIR)/serving-batch$(EXE): test/serving_batch.c test/serving_batch_provider.h test/serving_provider.h $(SERVING_HEADERS) $(BUILD_DIR)/libinkleberry-serving.a $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,test/serving_batch.c $(BUILD_DIR)/libinkleberry-serving.a,$(THREAD_LIBS) $(LDFLAGS),$@)
.PHONY: serving-batch-check
serving-batch-check: $(BUILD_DIR)/serving-batch$(EXE)
	$(BUILD_DIR)/serving-batch$(EXE)
serving-check: serving-batch-check

.PHONY: formal-serving-cohort-check
formal-serving-cohort-check:
	$(PYTHON) tools/formal/retirement.py --serving --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-serving-cohort)
serving-http-check: serving-batch-http-check
.PHONY: serving-batch-http-check
serving-batch-http-check: $(BUILD_DIR)/serving-http-host$(EXE)
	$(PYTHON) test/serving_batch_http.py $(BUILD_DIR)/serving-http-host$(EXE)
serving-sanitize: serving-batch-sanitize
serving-thread-sanitize: serving-batch-thread-sanitize
.PHONY: serving-batch-sanitize serving-batch-thread-sanitize
serving-batch-sanitize:
	$(SAN_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Iinclude -fsanitize=address,undefined -fno-sanitize-recover=all $(SERVING) test/serving_batch.c -pthread -o $(BUILD_DIR)/serving-batch-asan
	$(BUILD_DIR)/serving-batch-asan
serving-batch-thread-sanitize:
	$(SAN_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Iinclude -fsanitize=thread $(SERVING) test/serving_batch.c -pthread -o $(BUILD_DIR)/serving-batch-tsan
	$(BUILD_DIR)/serving-batch-tsan

endif

# M4 internal incremental lane lifecycle, using existing pinned TLC/Lean tooling.
.PHONY: formal-lanes-check
formal-lanes-check: $(BUILD_DIR)/batch-executor$(EXE)
	$(PYTHON) tools/formal/retirement.py --lanes --driver $(BUILD_DIR)/batch-executor$(EXE) --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-lanes-proof)

.PHONY: formal-provider-lanes-check
formal-provider-lanes-check:
	$(PYTHON) tools/formal/retirement.py --provider-lanes --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-provider-lanes-proof)

.PHONY: formal-refill-check
formal-refill-check: $(BUILD_DIR)/batch-executor$(EXE)
	$(PYTHON) tools/formal/retirement.py --refill --driver $(BUILD_DIR)/batch-executor$(EXE) --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-refill)

.PHONY: formal-provider-refill-check
formal-provider-refill-check: $(BUILD_DIR)/infer-batch-test$(EXE)
	$(PYTHON) tools/formal/retirement.py --provider-refill --driver $(BUILD_DIR)/infer-batch-test$(EXE) --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-provider-refill)

ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/serving-refill$(EXE): test/serving_refill.c test/serving_batch_provider.h test/serving_provider.h $(SERVING_HEADERS) $(BUILD_DIR)/libinkleberry-serving.a $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,test/serving_refill.c $(BUILD_DIR)/libinkleberry-serving.a,$(THREAD_LIBS) $(LDFLAGS),$@)
.PHONY: serving-refill-check
serving-refill-check: $(BUILD_DIR)/serving-refill$(EXE)
	$(BUILD_DIR)/serving-refill$(EXE)
serving-check: serving-refill-check
endif

ifneq ($(IFN_WINDOWS),1)
.PHONY: serving-refill-http-check serving-refill-sanitize serving-refill-thread-sanitize
serving-refill-http-check: $(BUILD_DIR)/serving-http-host$(EXE)
	$(PYTHON) test/serving_refill_http.py $(BUILD_DIR)/serving-http-host$(EXE)
serving-http-check: serving-refill-http-check
serving-refill-sanitize:
	$(SAN_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Iinclude -fsanitize=address,undefined -fno-sanitize-recover=all $(SERVING) test/serving_refill.c -pthread -o $(BUILD_DIR)/serving-refill-asan
	$(BUILD_DIR)/serving-refill-asan
serving-sanitize: serving-refill-sanitize
serving-refill-thread-sanitize:
	$(SAN_CC) -std=c11 -O1 -g -Wall -Wextra -Werror -Iinclude -fsanitize=thread $(SERVING) test/serving_refill.c -pthread -o $(BUILD_DIR)/serving-refill-tsan
	$(BUILD_DIR)/serving-refill-tsan
serving-thread-sanitize: serving-refill-thread-sanitize
endif

.PHONY: formal-serving-refill-check
formal-serving-refill-check:
	$(PYTHON) tools/formal/retirement.py --serving-refill --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-serving-refill)

.PHONY: prefill-fairness-check
prefill-fairness-check:
	$(PYTHON) test/prefill_fairness.py
check: prefill-fairness-check

.PHONY: formal-prefill-slices-check
formal-prefill-slices-check:
	$(PYTHON) tools/formal/retirement.py --prefill-slices --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-prefill-slices)

.PHONY: batch-executor-sanitize
batch-executor-sanitize:
	$(MAKE) BUILD_DIR=$(BUILD_DIR)/batch-asan HOST_STATIC=$(BUILD_DIR)/batch-asan/libinkleberry-codec.a CC='$(SAN_CC)' CFLAGS='-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all' LDFLAGS='-fsanitize=address,undefined' batch-executor-check
sanitize: batch-executor-sanitize

.PHONY: formal-provider-prefill-check
formal-provider-prefill-check:
	$(PYTHON) tools/formal/retirement.py --provider-prefill --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-provider-prefill)

.PHONY: formal-serving-prefill-check
formal-serving-prefill-check:
	$(PYTHON) tools/formal/retirement.py --serving-prefill --output $(if $(IFN_FORMAL_OUTPUT),$(IFN_FORMAL_OUTPUT),$(BUILD_DIR)/formal-serving-prefill)

.PHONY: cohort-soak-check
cohort-soak-check:
	$(PYTHON) test/cohort_soak.py
	$(PYTHON) test/fixed_cohort_soak.py
check: cohort-soak-check

# Diagnostics queue is a separate protocol from the serving output ring.
ifneq ($(IFN_WINDOWS),1)
$(BUILD_DIR)/formal-logger$(EXE): test/formal_logger.c apps/serve/serve_log.c apps/serve/serve_log.h $(BUILD_DIR)/libinkleberry-serving-http.a $(BUILD_DIR)/libinkleberry-serving.a
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -Iinclude,$< $(BUILD_DIR)/libinkleberry-serving-http.a $(BUILD_DIR)/libinkleberry-serving.a,$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: formal-logger-data-check formal-logger-check
formal-logger-data-check: $(BUILD_DIR)/formal-logger$(EXE)
	$(PYTHON) tools/formal/logger.py --driver $(BUILD_DIR)/formal-logger$(EXE)
	$(BUILD_DIR)/formal-logger$(EXE)
	$(PYTHON) test/formal_logger.py --cc '$(CC)' --flags '$(CFLAGS) $(LDFLAGS)' --http $(BUILD_DIR)/libinkleberry-serving-http.a --serving $(BUILD_DIR)/libinkleberry-serving.a
formal-logger-check: formal-logger-data-check
	$(PYTHON) tools/formal/logger.py --driver $(BUILD_DIR)/formal-logger$(EXE) --proofs
check serving-log-check: formal-logger-data-check
endif

# Vision V0: private CPU contract only; no CUDA, codecs or public ABI enablement.
$(BUILD_DIR)/vision-input$(EXE): test/vision_input.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-input-check
vision-input-check: $(BUILD_DIR)/vision-input$(EXE) $(BUILD_DIR)/vision-pixels$(EXE)
	$(BUILD_DIR)/vision-input$(EXE)
	$(PYTHON) test/vision_reference.py $(BUILD_DIR)/vision-pixels$(EXE)
check: vision-input-check
$(BUILD_DIR)/vision-pixels$(EXE): test/vision_pixels.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-fuzz-smoke
vision-fuzz-smoke: | $(BUILD_DIR)
	$(SAN_CC) -O1 -g $(CPPFLAGS) -std=c11 -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all $(HOST) fuzz/fuzz_vision.c -o $(BUILD_DIR)/fuzz-vision
	$(BUILD_DIR)/fuzz-vision -runs=$(FUZZ_RUNS) -max_total_time=$(FUZZ_SECONDS) -max_len=65536
fuzz-smoke: vision-fuzz-smoke

# Vision reference-feature handoff, diagnostic only; existing numeric taps.
$(BUILD_DIR)/vision-handoff.o: test/vision_handoff.c test/vision_override.h test/projection_capture.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-handoff$(EXE): $(BUILD_DIR)/vision-handoff.o $(BUILD_DIR)/numerical-forward.o $(BUILD_DIR)/numerical-prefill.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
$(BUILD_DIR)/vision-handoff-host$(EXE): test/vision_handoff_host.c test/vision_override.h $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-handoff-host-check
vision-handoff-host-check: $(BUILD_DIR)/vision-handoff-host$(EXE)
	$(BUILD_DIR)/vision-handoff-host$(EXE)
	$(PYTHON) test/vision_handoff_reference.py
check: $(BUILD_DIR)/vision-handoff.o vision-handoff-host-check

# Vision V1 model contract; CPU metadata only, never enables image inference.
$(BUILD_DIR)/vision-model$(EXE): test/vision_model.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-model-check
vision-model-check: $(BUILD_DIR)/vision-model$(EXE)
	$(BUILD_DIR)/vision-model$(EXE)
	$(PYTHON) test/vision_model.py $(BUILD_DIR)/vision-model$(EXE)
	$(PYTHON) -B test/small_vision_contract.py $(BUILD_DIR)/vision-model$(EXE)
check: vision-model-check

$(BUILD_DIR)/vision-patch-owner$(EXE): test/vision_patch_owner.c test/mock_gpu.h $(BUILD_DIR)/engine_vision_patch.o $(BUILD_DIR)/engine_vision_block.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(BUILD_DIR)/engine_vision_patch.o $(BUILD_DIR)/engine_vision_block.o $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-patch-owner-check
vision-patch-owner-check: $(BUILD_DIR)/vision-model$(EXE) $(BUILD_DIR)/vision-patch-owner$(EXE)
	$(PYTHON) test/vision_model.py $(BUILD_DIR)/vision-model$(EXE) $(BUILD_DIR)/vision-patch-owner$(EXE)
check: vision-patch-owner-check

$(BUILD_DIR)/vision-patch-native.o: test/vision_patch_native.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-patch-native$(EXE): $(BUILD_DIR)/vision-patch-native.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/vision-patch-native.o
.PHONY: vision-patch-grader-check
vision-patch-grader-check:
	$(PYTHON) test/vision_patch_grader.py
check: vision-patch-grader-check

# Independent composition arithmetic; never executes CUDA or imports Torch.
.PHONY: vision-composed-check
vision-composed-check:
	$(PYTHON) test/vision_composed_contract.py
check: vision-composed-check

$(BUILD_DIR)/vision-block-native.o: test/vision_block_native.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-block-native$(EXE): $(BUILD_DIR)/vision-block-native.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/vision-block-native.o

.PHONY: vision-block-qualification-check
vision-block-qualification-check:
	$(PYTHON) test/vision_block_qualification.py
check: vision-block-qualification-check

$(BUILD_DIR)/vision-block-scale.o: test/vision_block_scale.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-block-scale$(EXE): $(BUILD_DIR)/vision-block-scale.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/vision-block-scale.o
.PHONY: vision-block-scale-check
vision-block-scale-check:
	$(PYTHON) test/vision_block_scale.py
check: vision-block-scale-check

$(BUILD_DIR)/vision-encoder-native.o: test/vision_encoder_native.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-encoder-native$(EXE): $(BUILD_DIR)/vision-encoder-native.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/vision-encoder-native.o

$(BUILD_DIR)/vision-encoder-owner$(EXE): test/vision_encoder_owner.c test/mock_gpu.h $(BUILD_DIR)/vision_features.o $(BUILD_DIR)/engine_vision_session.o $(BUILD_DIR)/engine_vision_encoder.o $(BUILD_DIR)/engine_vision_block.o $(BUILD_DIR)/engine_vision_patch.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$(filter-out %.h $(BUILD_DIR)/config,$^),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-encoder-owner-check
vision-encoder-owner-check: $(BUILD_DIR)/vision-model$(EXE) $(BUILD_DIR)/vision-encoder-owner$(EXE)
	$(PYTHON) test/vision_model.py $(BUILD_DIR)/vision-model$(EXE) $(BUILD_DIR)/vision-encoder-owner$(EXE) --small-owner
check: vision-encoder-owner-check
.PHONY: vision-encoder-qualification-check
vision-encoder-qualification-check:
	$(PYTHON) test/vision_encoder_qualification.py
check: vision-encoder-qualification-check

$(BUILD_DIR)/vision-encoder-replay.o: test/vision_encoder_replay.c $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-encoder-replay$(EXE): $(BUILD_DIR)/vision-encoder-replay.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/vision-encoder-replay.o

$(BUILD_DIR)/vision-native-handoff.o: test/vision_native_handoff.c test/vision_override.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/vision-native-handoff$(EXE): $(BUILD_DIR)/vision-native-handoff.o $(BUILD_DIR)/numerical-forward.o $(BUILD_DIR)/numerical-prefill.o $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/vision-native-handoff.o

.PHONY: vision-native-handoff-check
vision-native-handoff-check:
	$(PYTHON) test/vision_native_handoff_qualification.py
check: vision-native-handoff-check

$(BUILD_DIR)/infer-vision$(EXE): test/infer_vision.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$(filter-out $(BUILD_DIR)/config,$^),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: infer-vision-check
infer-vision-check: $(BUILD_DIR)/infer-vision$(EXE)
	$(BUILD_DIR)/infer-vision$(EXE)
check: infer-vision-check

$(BUILD_DIR)/infer-vision-consumer$(EXE): test/infer_vision_consumer.c test/infer_mock.c $(INFER_STATIC) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$(filter-out $(BUILD_DIR)/config,$^),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: infer-vision-consumer-check
infer-vision-consumer-check: $(BUILD_DIR)/infer-vision-consumer$(EXE)
	$(BUILD_DIR)/infer-vision-consumer$(EXE)
check: infer-vision-consumer-check
.PHONY: infer-vision-installed-check
infer-vision-installed-check: DESTDIR = $(CURDIR)/$(BUILD_DIR)/stage
infer-vision-installed-check: PREFIX = /usr/local
infer-vision-installed-check: install $(BUILD_DIR)/infer-mock.pic.o
	$(call ifn_compile,$(CC),$(CFLAGS) $(WARNFLAGS) -I$(BUILD_DIR)/stage/usr/local/include,test/infer_vision_consumer.c,$(BUILD_DIR)/infer-vision-installed.o)
	$(call ifn_program,$(CC),,$(BUILD_DIR)/infer-vision-installed.o $(BUILD_DIR)/infer-mock.pic.o $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(INFER_STATIC)) $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(HOST_STATIC)),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$(BUILD_DIR)/infer-vision-installed$(EXE))
	$(BUILD_DIR)/infer-vision-installed$(EXE)
	$(call ifn_compile,$(CXX),$(CXX_WARNFLAGS) -I$(BUILD_DIR)/stage/usr/local/include $(CXX_LANGUAGE),test/infer_vision_consumer.c,$(BUILD_DIR)/infer-vision-installed-cpp.o)
	$(call ifn_program,$(CC),,$(BUILD_DIR)/infer-vision-installed-cpp.o $(BUILD_DIR)/infer-mock.pic.o $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(INFER_STATIC)) $(BUILD_DIR)/stage/usr/local/lib/$(notdir $(HOST_STATIC)),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$(BUILD_DIR)/infer-vision-installed-cpp$(EXE))
	$(BUILD_DIR)/infer-vision-installed-cpp$(EXE)
install-check: infer-vision-installed-check

$(BUILD_DIR)/infer-vision-native.o: test/infer_vision_native.c $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/infer-vision-native$(EXE): $(BUILD_DIR)/infer-vision-native.o $(INFER_STATIC) $(GPU_STATIC) $(HOST_STATIC)
	$(call ifn_program,$(CXX),,$^,$(CUDA_LIBS) $(LDFLAGS),$@)
check: $(BUILD_DIR)/infer-vision-native.o

# Codec fuzzing stays outside core/provider builds, using injected bounded arenas.
ifneq ($(IFN_WINDOWS),1)
.PHONY: image-fuzz-smoke
image-fuzz-smoke: | $(BUILD_DIR)
	$(SAN_CC) -O1 -g $(CPPFLAGS) -Ivendor/stb -std=c11 -fwrapv -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all src/serving/media/image.c src/model/vision_input.c src/core/foundation.c fuzz/fuzz_image.c -lm -o $(BUILD_DIR)/fuzz-image
	$(PYTHON) test/image_corpus.py $(BUILD_DIR)/image-corpus
	$(BUILD_DIR)/fuzz-image $(BUILD_DIR)/image-corpus -runs=3000 -max_len=65536
fuzz-smoke: image-fuzz-smoke
endif


# CPU reference: packed checkpoint conversions, with strict FP32 flags.
$(BUILD_DIR)/cpu-weight-decode$(EXE): test/cpu_weight_decode.c src/cpu/weight_decode.c $(CPU_REFERENCE_HEADERS) $(PUBLIC_HEADERS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< src/cpu/weight_decode.c,$(LDFLAGS) $(LDLIBS),$@)
$(BUILD_DIR)/cpu-projection$(EXE): test/cpu_projection.c $(CPU_REFERENCE) $(CPU_REFERENCE_HEADERS) $(HOST_STATIC) $(IFN_HEADER_DEPS) $(BUILD_DIR)/config $(IFN_CPU_SIMD_OBJ)
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(IFN_CPU_SELECTOR_FLAGS),$< $(CPU_REFERENCE) $(IFN_CPU_SIMD_OBJ) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: cpu-reference-check
cpu-reference-check: $(BUILD_DIR)/cpu-weight-decode$(EXE) $(BUILD_DIR)/cpu-projection$(EXE) $(BUILD_DIR)/cpu-simd$(EXE)
	$(BUILD_DIR)/cpu-weight-decode$(EXE)
	$(BUILD_DIR)/cpu-projection$(EXE)
	$(BUILD_DIR)/cpu-simd$(EXE)
check: cpu-reference-check

IFN_CPU_SDK = $(BUILD_DIR)/cpu-sdk
IFN_CPU_STAGED_MODULE = $(abspath $(IFN_CPU_SDK)/lib/$(notdir $(IFN_CPU_MODULE)))
ifeq ($(IFN_WINDOWS),1)
IFN_CPU_CONSUMER_MODULE = "$$(cygpath -aw '$(IFN_CPU_STAGED_MODULE)')"
else
IFN_CPU_CONSUMER_MODULE = "$(IFN_CPU_STAGED_MODULE)"
endif
ifeq ($(IFN_NATIVE_MSVC),)
ifeq ($(shell uname -s),Linux)
IFN_CPU_LOADER_LIBS = -ldl
endif
endif
.PHONY: cpu-provider-check cpu-provider-model-check
cpu-provider-check: $(IFN_CPU_MODULE)
	$(MAKE) cpu-provider-install DESTDIR=$(abspath $(IFN_CPU_SDK)) LIBDIR=/lib INCLUDEDIR=/include
	$(call ifn_program,$(CC),$(CFLAGS) $(WARNFLAGS) -I$(IFN_CPU_SDK)/include,test/cpu_provider.c,$(LDFLAGS) $(IFN_CPU_LOADER_LIBS),$(BUILD_DIR)/cpu-provider-consumer$(EXE))
	$(BUILD_DIR)/cpu-provider-consumer$(EXE) $(IFN_CPU_CONSUMER_MODULE)
IFN_CPU_TEST_PROFILE ?= cpu-scalar-fp32-v1
cpu-provider-model-check: cpu-provider-check
	$(BUILD_DIR)/cpu-provider-consumer$(EXE) $(IFN_CPU_CONSUMER_MODULE) "$(IFN_CPU_MODEL_DIR)" "$(IFN_CPU_TEST_PROFILE)"
check: cpu-provider-check

$(BUILD_DIR)/cpu-context$(EXE): test/cpu_context.c src/model/small/geometry.h src/cpu/small_attention.h $(CPU_REFERENCE) $(CPU_REFERENCE_HEADERS) $(HOST_STATIC) $(IFN_HEADER_DEPS) $(BUILD_DIR)/config $(IFN_CPU_SIMD_OBJ)
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(IFN_CPU_SELECTOR_FLAGS),$< $(CPU_REFERENCE) $(IFN_CPU_SIMD_OBJ) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: cpu-context-driver cpu-context-check
cpu-context-driver: $(BUILD_DIR)/cpu-context$(EXE)
cpu-context-check: cpu-context-driver
	$(BUILD_DIR)/cpu-context$(EXE) --window-fixture
check: cpu-context-check

$(BUILD_DIR)/cpu-simd$(EXE): test/cpu_simd.c src/cpu/simd.c src/cpu/attention.c src/cpu/operators.c src/cpu/weights.c src/cpu/weight_decode.c $(CPU_REFERENCE_HEADERS) $(IFN_CPU_SIMD_OBJ) $(HOST_STATIC) $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(IFN_CPU_SELECTOR_FLAGS),$< src/cpu/simd.c src/cpu/attention.c src/cpu/operators.c src/cpu/weights.c src/cpu/weight_decode.c $(IFN_CPU_SIMD_OBJ) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

# Private Small qualification only. No dependency from Mini or installed consumers.
$(BUILD_DIR)/small_checkpoint_pins.inc: tools/small_checkpoint_pins.py tools/inkling2_small_reference.json | $(BUILD_DIR)
	$(PYTHON) $< > $@.tmp && mv $@.tmp $@

.PHONY: small-preflight
small-preflight: $(BUILD_DIR)/small-preflight
$(BUILD_DIR)/small-preflight: test/small_preflight.c src/model/small/small_checkpoint.c src/model/small/small_checkpoint.h $(BUILD_DIR)/small_checkpoint_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_SMALL_OMP) -I$(BUILD_DIR) test/small_preflight.c src/model/small/small_checkpoint.c $(HOST_STATIC) $(LDFLAGS) $(LDLIBS) -o $@

.PHONY: small-admission-check
$(BUILD_DIR)/small-vision-host: test/small_persistent/vision_host.c experimental/small/host/vision.h experimental/small/host/inkling2_small_handoff.h $(BUILD_DIR)/vision_features.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -Iexperimental/small/host $< $(BUILD_DIR)/vision_features.o $(HOST_STATIC) $(LDFLAGS) $(LDLIBS) -o $@
small-admission-check: $(BUILD_DIR)/small-admission $(BUILD_DIR)/small-cohort $(BUILD_DIR)/small-vision-host
	$(BUILD_DIR)/small-vision-host
	$<
	$(BUILD_DIR)/small-cohort
$(BUILD_DIR)/small-cohort: test/small_cohort.c src/engine/small/cohort.h include/ifn_core.h $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD_DIR)/small-admission: src/core/state_layout.h src/model/small/state.h src/model/small/geometry.h src/model/small/quant.h src/core/quant_blocks.h test/small_admission.c test/filesystem.h src/model/small/mapped.c src/model/small/mapped.h src/engine/small/greedy.c src/engine/small/greedy.h src/engine/small/plan.c src/engine/small/plan.h src/model/small/small_checkpoint.c src/model/small/small_checkpoint.h $(BUILD_DIR)/small_checkpoint_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) -I$(BUILD_DIR) test/small_admission.c src/model/small/mapped.c src/engine/small/greedy.c src/engine/small/plan.c src/model/small/small_checkpoint.c $(HOST_STATIC) $(LDFLAGS) $(LDLIBS) -o $@

# Synthetic projected rows require neither a native decoder nor a GPU.
$(BUILD_DIR)/vision-features$(EXE): test/vision_features.c $(BUILD_DIR)/vision_features.o $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(BUILD_DIR)/vision_features.o $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-features-check
vision-features-check: $(BUILD_DIR)/vision-features$(EXE)
	$(BUILD_DIR)/vision-features$(EXE)
check: vision-features-check

# No native engine headers, Mini provider objects or GPU library required.
$(BUILD_DIR)/vision-policy$(EXE): test/vision_policy.c src/infer/infer_vision_input.c src/infer/infer.c $(HOST_STATIC) $(IFN_HEADER_DEPS) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(IFN_CONFORMANCE_FLAGS) -Isrc/model $(CFLAGS) $(WARNFLAGS),$< src/infer/infer_vision_input.c src/infer/infer.c $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)
.PHONY: vision-policy-check
vision-policy-check: $(BUILD_DIR)/vision-policy$(EXE)
	$(BUILD_DIR)/vision-policy$(EXE)
check: vision-policy-check

.PHONY: ordered-shard-check
check: ordered-shard-check
ordered-shard-check: $(BUILD_DIR)/ordered-shards$(EXE)
	$<
$(BUILD_DIR)/ordered-shards$(EXE): test/ordered_shards.c $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_MODEL = src/model/nemochonk/checkpoint.c
.PHONY: nano-check
check: nano-check
nano-check: $(BUILD_DIR)/nano-checkpoint$(EXE)
	$(PYTHON) -B test/nano_reference.py
	$<
$(BUILD_DIR)/nano_pins.inc: tools/nano_pins.py tools/mistral_layout.py tools/mistral_inventory.py config/mistral-nano-pins.json | $(BUILD_DIR)
	$(PYTHON) -B tools/nano_pins.py $@
$(BUILD_DIR)/nano-checkpoint$(EXE): test/nano_checkpoint.c $(NANO_MODEL) src/model/nemochonk/checkpoint.h $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< $(NANO_MODEL) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

.PHONY: mxfp4-check
nano-check: mxfp4-check
mxfp4-check: $(BUILD_DIR)/mxfp4$(EXE)
	$<
$(BUILD_DIR)/mxfp4$(EXE): test/mxfp4_decode.c src/cpu/mxfp4.c src/cpu/mxfp4.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< src/cpu/mxfp4.c,$(LDFLAGS) $(LDLIBS),$@)

NANO_MIXER = $(NANO_MODEL) src/model/nemochonk/gdp.c src/cpu/nemochonk/mixer.c src/cpu/operators.c src/cpu/weights.c src/cpu/weight_decode.c
.PHONY: nano-mixer-check
nano-check: nano-mixer-check
nano-mixer-check: $(BUILD_DIR)/nano-mixer$(EXE)
	$(PYTHON) -B test/nano_mixer.py $<
$(BUILD_DIR)/nano-mixer$(EXE): test/nano_mixer.c $(NANO_MIXER) src/model/nemochonk/gdp.h src/model/nemochonk/checkpoint.h src/cpu/nemochonk/mixer.h src/cpu/nemochonk/round.h $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_MIXER) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

# A separate executable prevents fixture identities entering the pinned reader.
.PHONY: nano-admission-check
nano-check: nano-admission-check
nano-admission-check: $(BUILD_DIR)/nano-fixture$(EXE) $(BUILD_DIR)/nano-checkpoint$(EXE)
	$(PYTHON) -B test/nano_admission.py $^
$(BUILD_DIR)/nano-fixture-pins/nano_pins.inc: test/nano_admission.py | $(BUILD_DIR)
	$(PYTHON) -B $< --emit $@
$(BUILD_DIR)/nano-fixture$(EXE): test/nano_checkpoint.c $(NANO_MODEL) src/model/nemochonk/checkpoint.h $(BUILD_DIR)/nano-fixture-pins/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR)/nano-fixture-pins $(CFLAGS) $(WARNFLAGS),$< $(NANO_MODEL) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_ROUTED = $(NANO_MODEL) src/model/nemochonk/experts.c src/cpu/nemochonk/routed.c src/cpu/mxfp4.c src/cpu/operators.c src/cpu/weights.c src/cpu/weight_decode.c
.PHONY: nano-routed-check
nano-check: nano-routed-check
nano-routed-check: $(BUILD_DIR)/nano-routed$(EXE)
	$(PYTHON) -B test/nano_routed.py $<
$(BUILD_DIR)/nano-routed$(EXE): test/nano_routed.c $(NANO_ROUTED) src/model/nemochonk/experts.h src/model/nemochonk/checkpoint.h src/cpu/nemochonk/routed.h src/cpu/nemochonk/round.h src/cpu/mxfp4.h $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_ROUTED) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_SPARSE = src/cpu/nemochonk/sparse.c src/cpu/operators.c src/cpu/weights.c src/cpu/weight_decode.c
.PHONY: nano-sparse-check
nano-check: nano-sparse-check
nano-sparse-check: $(BUILD_DIR)/nano-sparse$(EXE)
	$(PYTHON) -B test/nano_sparse.py $<
$(BUILD_DIR)/nano-sparse$(EXE): test/nano_sparse.c $(NANO_SPARSE) src/cpu/nemochonk/sparse.h $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_SPARSE) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

# Opt-in, external immutable checkpoint. NumPy is confined to the independent oracle.
.PHONY: nano-real-check
nano-real-check: $(BUILD_DIR)/nano-real$(EXE)
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -B test/nano_real.py $< "$(NANO_CHECKPOINT)"
NANO_REAL = $(sort $(NANO_MIXER) $(NANO_ROUTED) $(NANO_SPARSE) src/cpu/mxfp8_encode.c)
$(BUILD_DIR)/nano-real$(EXE): test/nano_real.c $(NANO_REAL) $(wildcard src/model/nemochonk/*.h src/cpu/nemochonk/*.h src/cpu/*.h) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_REAL) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

.PHONY: mxfp8-pack-check
nano-check: mxfp8-pack-check
mxfp8-pack-check: $(BUILD_DIR)/mxfp8-pack$(EXE)
	$<
$(BUILD_DIR)/mxfp8-pack$(EXE): test/mxfp8_pack.c src/cpu/mxfp8_encode.c src/cpu/mxfp8_encode.h src/cpu/weight_decode.c src/cpu/weight_decode.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< src/cpu/mxfp8_encode.c src/cpu/weight_decode.c,$(LDFLAGS) $(LDLIBS),$@)

NANO_TEXT = $(NANO_MODEL) src/model/nemochonk/gdp.c src/model/nemochonk/experts.c src/model/nemochonk/text.c
NANO_TEXT_HEADERS = $(wildcard src/model/nemochonk/*.h)
.PHONY: nano-bind-check
nano-check: nano-bind-check
nano-bind-check: $(BUILD_DIR)/nano-text-bind$(EXE)
	$<
$(BUILD_DIR)/nano-text-bind$(EXE): test/nano_text_bind.c $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< $(NANO_TEXT) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_RESIDUAL = src/cpu/nemochonk/residual.c src/cpu/operators.c src/cpu/weights.c src/cpu/weight_decode.c
.PHONY: nano-residual-check
nano-check: nano-residual-check
nano-residual-check: $(BUILD_DIR)/nano-residual$(EXE)
	$<
$(BUILD_DIR)/nano-residual$(EXE): test/nano_residual.c $(NANO_RESIDUAL) $(NANO_TEXT_HEADERS) src/cpu/nemochonk/round.h src/cpu/nemochonk/residual.h $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_RESIDUAL) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_PROJECTION = src/cpu/nemochonk/projection.c src/cpu/mxfp8_encode.c src/cpu/weight_decode.c
NANO_CPU_HEADERS = $(NANO_TEXT_HEADERS) $(wildcard src/cpu/nemochonk/*.h) src/cpu/mxfp8_encode.h
.PHONY: nano-projection-check
nano-check: nano-projection-check
nano-projection-check: $(BUILD_DIR)/nano-projection$(EXE)
	$<
$(BUILD_DIR)/nano-projection$(EXE): test/nano_projection.c $(NANO_PROJECTION) $(NANO_CPU_HEADERS) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_PROJECTION) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_BLOCK = $(sort $(NANO_TEXT) $(NANO_REAL) $(NANO_PROJECTION) $(NANO_RESIDUAL) src/cpu/nemochonk/block.c)
.PHONY: nano-block-check
nano-check: nano-block-check
nano-block-check: $(BUILD_DIR)/nano-block$(EXE)
	$<
$(BUILD_DIR)/nano-block$(EXE): test/nano_block.c $(NANO_BLOCK) $(NANO_CPU_HEADERS) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_BLOCK) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_ATTENTION = $(sort $(NANO_SPARSE) $(NANO_PROJECTION) src/cpu/nemochonk/attention.c)
.PHONY: nano-attention-check
nano-check: nano-attention-check
nano-attention-check: $(BUILD_DIR)/nano-attention$(EXE)
	$<
$(BUILD_DIR)/nano-attention$(EXE): test/nano_attention.c $(NANO_ATTENTION) $(NANO_CPU_HEADERS) $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_ATTENTION) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

NANO_LANE = $(sort $(NANO_BLOCK) $(NANO_ATTENTION) src/cpu/nemochonk/lane.c)
.PHONY: nano-lane-check
nano-check: nano-lane-check
nano-lane-check: $(BUILD_DIR)/nano-lane$(EXE)
	$<
$(BUILD_DIR)/nano-lane$(EXE): test/nano_lane.c $(NANO_LANE) $(NANO_CPU_HEADERS) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_LANE) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

$(BUILD_DIR)/nano-capture$(EXE): test/nano_capture.c test/nano_trace_input.h $(NANO_LANE) $(NANO_CPU_HEADERS) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_LANE) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

# Isolate only recurrent decay rounding. The ordinary CPU reference stays separate.
$(BUILD_DIR)/nano-decay-capture$(EXE): test/nano_capture.c test/nano_trace_input.h $(NANO_LANE) $(NANO_CPU_HEADERS) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_GDP_DECAY_CONTROL,$< $(NANO_LANE) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

.PHONY: nano-connected-check
nano-connected-check: $(BUILD_DIR)/nano-capture$(EXE)
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -B test/nano_connected.py $< "$(NANO_CHECKPOINT)"

NANO_TEKKEN = $(NANO_MODEL) src/model/nemochonk/tekken.c
.PHONY: nano-tekken-check
nano-check: nano-tekken-check
nano-tekken-check: $(BUILD_DIR)/nano-tekken$(EXE)
	$<
$(BUILD_DIR)/nano-tekken$(EXE): test/nano_tekken.c $(NANO_TEKKEN) $(NANO_TEXT_HEADERS) src/model/tokenizer.h $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< $(NANO_TEKKEN) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

$(BUILD_DIR)/tekken_classes.inc: tools/tekken_classes.py config/nano/tekken-16.txt | $(BUILD_DIR)
	$(PYTHON) -B $< $@
NANO_ENCODE = $(NANO_TEKKEN) src/model/nemochonk/encode.c
.PHONY: nano-encode-check
nano-check: nano-encode-check
nano-encode-check: $(BUILD_DIR)/nano-encode$(EXE)
	$<
$(BUILD_DIR)/nano-encode$(EXE): test/nano_encode.c test/nano_trace_input.h $(NANO_ENCODE) $(NANO_TEXT_HEADERS) src/model/tokenizer.h $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< $(NANO_ENCODE) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

# Separate qualification image. No fast math or additional production objects.
NANO_GPU_CONTROL = $(NANO_TEXT) src/cpu/mxfp4.c src/cpu/mxfp8_encode.c src/cpu/weights.c src/cpu/weight_decode.c
$(BUILD_DIR)/nano-subgroup-cuda.o: test/nano_cuda.cu cuda/spark_mxfp4.cuh src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_SUBGROUP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-subgroup-cuda: $(BUILD_DIR)/nano-subgroup-cuda.o $(BUILD_DIR)/checked-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/checked-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-dynamic-cuda.o $(BUILD_DIR)/nano-vector8-cuda.o: test/nano_cuda.cu cuda/spark_mxfp8.cuh src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_WARP_CONTROL -DIFN_MX8_WARP_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_MX8_VECTOR_CONTROL $(if $(filter nano-dynamic-cuda.o,$(@F)),-DIFN_DYNAMIC_WARP_CONTROL) -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-vector8-cuda: $(BUILD_DIR)/nano-vector8-cuda.o $(BUILD_DIR)/vector-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/vector-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-dynamic-cuda: $(BUILD_DIR)/nano-dynamic-cuda.o $(BUILD_DIR)/dynamic-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/dynamic-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-octet-cuda.o: test/nano_cuda.cu cuda/spark_bf16.cuh src/cpu/nemochonk/round.h src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_WARP_CONTROL -DIFN_MX8_WARP_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_BF16_OCTET_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-octet-cuda: $(BUILD_DIR)/nano-octet-cuda.o $(BUILD_DIR)/warp-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-grouped-vector-cuda.o: test/nano_cuda.cu cuda/spark_mxfp4.cuh src/engine/ordered/experts.h src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_WARP_CONTROL -DIFN_MX8_WARP_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_MX4_SUBGROUP_CONTROL -DIFN_MX4_GROUP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-grouped-vector-cuda: $(BUILD_DIR)/nano-grouped-vector-cuda.o $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/vector-grouped-experts.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/vector-grouped-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-pair-cuda: $(BUILD_DIR)/nano-grouped-vector-cuda.o $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/pair-experts.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/pair-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-four-cuda: $(BUILD_DIR)/nano-grouped-vector-cuda.o $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/four-experts.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/four-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-grouped-cuda.o: test/nano_cuda.cu src/engine/ordered/experts.h src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_WARP_CONTROL -DIFN_MX8_WARP_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_MX4_GROUP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-grouped-cuda: $(BUILD_DIR)/nano-grouped-cuda.o $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/grouped-experts.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/grouped-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-bf16-cuda.o $(BUILD_DIR)/nano-mx8-cuda.o: test/nano_cuda.cu src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_WARP_CONTROL -DIFN_MX8_WARP_CONTROL $(if $(filter nano-bf16-cuda.o,$(@F)),-DIFN_BF16_WARP_CONTROL) -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-cuda: $(BUILD_DIR)/nano-bf16-cuda.o $(BUILD_DIR)/warp-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mx8-cuda: $(BUILD_DIR)/nano-mx8-cuda.o $(BUILD_DIR)/warp-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/warp-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-warp-cuda.o: test/nano_cuda.cu src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_WARP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-warp-cuda: $(BUILD_DIR)/nano-warp-cuda.o $(BUILD_DIR)/checked-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/checked-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-cuda.o: test/nano_cuda.cu src/engine/ordered/scaled.h src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-cuda: $(BUILD_DIR)/nano-cuda.o $(BUILD_DIR)/checked-scaled.o $(NANO_GPU_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GPU_CONTROL) $< $(BUILD_DIR)/checked-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-cuda-check
nano-cuda-check: $(BUILD_DIR)/nano-cuda
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

NANO_REQUEST = src/model/nemochonk/tekken.c src/infer/nemochonk/model.c src/infer/nemochonk/session.c src/infer/nemochonk/request.c src/infer/infer.c src/infer/infer_lifecycle.c src/infer/infer_request.c
NANO_EXECUTOR = $(NANO_LANE) src/infer/cpu/nemochonk/executor.c $(NANO_REQUEST)
.PHONY: nano-executor-check
nano-check: nano-executor-check
nano-executor-check: $(BUILD_DIR)/nano-executor$(EXE)
	$<
$(BUILD_DIR)/nano-executor$(EXE): test/nano_executor.c test/nano_request_trial.h test/nano_callback.h test/nano_prefix.h $(NANO_EXECUTOR) src/model/tokenizer.h $(NANO_CPU_HEADERS) src/infer/cpu/nemochonk/executor.h src/infer/nemochonk/request.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -DIFN_INFER_COMMON_ONLY -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_EXECUTOR) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)

NANO_CHAT_REQUEST = $(NANO_MODEL) src/model/nemochonk/encode.c src/infer/nemochonk/chat_request.c
NANO_CHAT = $(sort $(NANO_EXECUTOR) $(NANO_CHAT_REQUEST)) src/infer/nemochonk/provider.c src/infer/cpu/nemochonk/cpu_provider.c
nano-check: nano-chat-request-check
.PHONY: nano-chat-request-check
nano-chat-request-check: $(BUILD_DIR)/nano-chat-request$(EXE)
	$<
$(BUILD_DIR)/nano-chat-request$(EXE): test/nano_chat_request.c $(NANO_CHAT_REQUEST) $(NANO_REQUEST) src/infer/nemochonk/extension.h $(NANO_TEXT_HEADERS) src/model/tokenizer.h src/infer/nemochonk/chat_request.h src/infer/nemochonk/request.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -DIFN_INFER_COMMON_ONLY -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_CHAT_REQUEST) $(NANO_REQUEST) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)

nano-check: nano-model-check
.PHONY: nano-model-check
nano-model-check: $(BUILD_DIR)/nano-model$(EXE)
	$<
$(BUILD_DIR)/nano-model$(EXE): test/nano_model.c $(NANO_MODEL) $(NANO_REQUEST) $(NANO_TEXT_HEADERS) src/model/tokenizer.h src/infer/nemochonk/request.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -DIFN_INFER_COMMON_ONLY -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_MODEL) $(NANO_REQUEST) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)

nano-check: nano-provider-check
.PHONY: nano-provider-check
nano-provider-check: $(BUILD_DIR)/nano-chat$(EXE)
	$< --api-check
	$(PYTHON) -B test/nano_quality.py --check
	$(PYTHON) -B test/nano_tasks.py --check
	$(PYTHON) -B test/nano_performance.py --check
	$(PYTHON) -B test/nano_decode_budget.py --check
	$(PYTHON) -B test/nano_timeline.py --check
$(BUILD_DIR)/nano-chat$(EXE): test/nano_chat.c test/nano_prefix.h $(NANO_CHAT) src/infer/nemochonk/provider.h src/infer/nemochonk/extension.h src/infer/nemochonk/chat_request.h $(NANO_CPU_HEADERS) src/model/tokenizer.h src/infer/cpu/nemochonk/executor.h src/infer/nemochonk/request.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -DIFN_INFER_COMMON_ONLY -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_CHAT) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)

# Exercise copied-input admission and pre-run cancellation against test pins.
# The same synthetic directory must fail admission with production pins.
nano-executor-check: nano-session-fixture-check
.PHONY: nano-session-fixture-check
nano-session-fixture-check: $(BUILD_DIR)/nano-session-fixture$(EXE) $(BUILD_DIR)/nano-executor$(EXE)
	$(PYTHON) -B test/nano_admission.py $^
$(BUILD_DIR)/nano-session-fixture$(EXE): test/nano_executor.c test/nano_request_trial.h test/nano_callback.h test/nano_prefix.h $(NANO_EXECUTOR) src/model/tokenizer.h $(NANO_CPU_HEADERS) src/infer/cpu/nemochonk/executor.h src/infer/nemochonk/request.h $(IFN_HEADER_DEPS) $(BUILD_DIR)/nano-fixture-pins/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -DIFN_INFER_COMMON_ONLY -DIFN_NANO_ADMISSION_ONLY -I$(BUILD_DIR)/nano-fixture-pins $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP),$< $(NANO_EXECUTOR) $(HOST_STATIC),$(THREAD_LIBS) $(LDFLAGS) $(LDLIBS),$@)

$(BUILD_DIR)/tile-gdp.o $(BUILD_DIR)/octet-gdp.o: cuda/spark_bf16.cuh
$(BUILD_DIR)/ordered-tile-gdp.o $(BUILD_DIR)/tile-gdp.o $(BUILD_DIR)/octet-gdp.o $(BUILD_DIR)/warp-gdp.o $(BUILD_DIR)/key-gdp.o $(BUILD_DIR)/tree-gdp.o $(BUILD_DIR)/rsqrt-gdp.o $(BUILD_DIR)/carry-gdp.o $(BUILD_DIR)/wide-gdp.o $(BUILD_DIR)/checked-ordered.o: src/cuda/checked_ordered.cu src/engine/ordered/checked.h src/core/ordered/gdp_types.h src/cuda/ordered_gdp.hpp cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(if $(filter wide-gdp.o carry-gdp.o,$(@F)),-DIFN_GDP_WIDE_CONTROL) $(if $(filter carry-gdp.o,$(@F)),-DIFN_GDP_CARRY_CONTROL) $(if $(filter rsqrt-gdp.o tree-gdp.o key-gdp.o,$(@F)),-DIFN_GDP_RSQRT_CONTROL) $(if $(filter tree-gdp.o,$(@F)),-DIFN_GDP_TREE_CONTROL) $(if $(filter key-gdp.o,$(@F)),-DIFN_GDP_KEY_TREE_CONTROL) $(if $(filter warp-gdp.o octet-gdp.o tile-gdp.o ordered-tile-gdp.o,$(@F)),-DIFN_BF16_WARP_CONTROL) $(if $(filter octet-gdp.o tile-gdp.o,$(@F)),-DIFN_BF16_OCTET_CONTROL) $(if $(filter tile-gdp.o ordered-tile-gdp.o,$(@F)),-DIFN_GDP_TILE_CONTROL) -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-spans.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-spans: $(BUILD_DIR)/nano-rms-spans.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-seed.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-seed: $(BUILD_DIR)/nano-rms-seed.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-half.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-half: $(BUILD_DIR)/nano-rms-half.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-variance.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_VARIANCE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-variance: $(BUILD_DIR)/nano-rms-variance.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-wide.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-wide: $(BUILD_DIR)/nano-rms-wide.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-long.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-eight.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_EIGHT_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-long: $(BUILD_DIR)/nano-rms-long.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-eight: $(BUILD_DIR)/nano-rms-eight.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-chunks.o: test/nano_rms_chunks.cu cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-chunks: $(BUILD_DIR)/nano-rms-chunks.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

$(BUILD_DIR)/checked-bf16-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-expert-graph.o: test/nano_expert_graph.cu src/core/sha256.h src/engine/ordered/experts.h src/core/ordered/route_types.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_GROUP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-expert-graph: $(BUILD_DIR)/nano-expert-graph.o $(BUILD_DIR)/joint-experts.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(BUILD_DIR)/joint-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-expert-unrolled: $(BUILD_DIR)/nano-expert-graph.o $(BUILD_DIR)/unrolled-experts.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(BUILD_DIR)/unrolled-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-expert-pair.o: test/nano_expert_graph.cu src/core/sha256.h src/engine/ordered/experts.h src/core/ordered/route_types.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_GROUP_CONTROL -DIFN_MX4_PAIR_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-expert-pair: $(BUILD_DIR)/nano-expert-pair.o $(BUILD_DIR)/pair-experts.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(BUILD_DIR)/pair-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-expert-four.o: test/nano_expert_graph.cu src/core/sha256.h src/engine/ordered/experts.h src/core/ordered/route_types.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX4_GROUP_CONTROL -DIFN_MX4_FOUR_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-expert-four: $(BUILD_DIR)/nano-expert-four.o $(BUILD_DIR)/four-experts.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(BUILD_DIR)/four-experts.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

$(BUILD_DIR)/short-bf16-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_1536_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-short.o: test/nano_bf16_band.cu cuda/bf16_band.cuh src/engine/ordered/bf16_band.h cuda/spark_bf16.cuh src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_1536_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-short: $(BUILD_DIR)/nano-bf16-short.o $(BUILD_DIR)/short-bf16-band.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-band-sweep.o: test/nano_band_sweep.cu cuda/bf16_band.cuh cuda/ordered_argmax.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-band-sweep: $(BUILD_DIR)/nano-band-sweep.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-bf16-band.o: test/nano_bf16_band.cu cuda/bf16_band.cuh src/engine/ordered/bf16_band.h cuda/spark_bf16.cuh src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-band: $(BUILD_DIR)/nano-bf16-band.o $(BUILD_DIR)/checked-bf16-band.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(BUILD_DIR)/checked-bf16-band.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/unrolled-bf16-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_UNROLL_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/shape-bf16-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_SHAPE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/finite-gdp.o: src/cuda/checked_ordered.cu src/engine/ordered/checked.h src/core/ordered/gdp_types.h src/cuda/ordered_gdp.hpp cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(BUILD_DIR)/config cuda/spark_bf16.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_BF16_OCTET_CONTROL -DIFN_GDP_TILE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/prologue-gdp.o: src/cuda/checked_ordered.cu src/engine/ordered/checked.h src/core/ordered/gdp_types.h src/cuda/ordered_gdp.hpp cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(BUILD_DIR)/config cuda/spark_bf16.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_BF16_OCTET_CONTROL -DIFN_GDP_TILE_CONTROL -DIFN_GDP_PROLOGUE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/fuse-gdp.o: src/cuda/checked_ordered.cu src/engine/ordered/checked.h src/core/ordered/gdp_types.h src/cuda/ordered_gdp.hpp cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(BUILD_DIR)/config cuda/spark_bf16.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_BF16_WARP_CONTROL -DIFN_BF16_OCTET_CONTROL -DIFN_GDP_TILE_CONTROL -DIFN_GDP_PROLOGUE_CONTROL -DIFN_GDP_FUSE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/finite-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/source-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -DIFN_FP8_SOURCE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/power-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/curve-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/round-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -DIFN_FP8_ROUND_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/stage-fp8-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -DIFN_FP8_ROUND_CONTROL -DIFN_FP8_STAGE_CONTROL -Iinclude -c $< -o $@
# Isolated MXFP8 experiments share the checked status and conversion ABI.
NANO_WAVE_FLAGS = -DIFN_FINITE_WRITE_CONTROL -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL -DIFN_MX8_PAIR_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_MX8_TRIPLET_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -DIFN_FP8_ROUND_CONTROL -DIFN_FP8_STAGE_CONTROL
$(BUILD_DIR)/quad-fp8-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(NANO_WAVE_FLAGS) -DIFN_MX8_QUAD_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/parity-quad-fp8-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh cuda/ordered_residual.cuh src/engine/ordered/replay.h src/cuda/sparse_replay.hpp
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(NANO_WAVE_FLAGS) -DIFN_MX8_QUAD_CONTROL -DIFN_PARITY_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-wave-%.o: test/nano_mx8_wave.cu test/nano_mx8_wave.cuh cuda/spark_mxfp8.cuh src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/ordered/scaled.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h src/core/sha256.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(NANO_WAVE_FLAGS) \
	    -DIFN_MX8_THREADS=$(word 1,$(subst -, ,$*)) -DIFN_MX8_ROWS=$(word 2,$(subst -, ,$*)) \
	    $(if $(findstring nc4,$*),-DIFN_MX8_NC4) $(if $(findstring nc8,$*),-DIFN_MX8_NC8) \
	    $(if $(findstring shared,$*),-DIFN_MX8_SHARED) -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-wave-%: $(BUILD_DIR)/nano-wave-%.o $(BUILD_DIR)/stage-fp8-scaled.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/finite-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config cuda/spark_bf16.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_BAND_SHAPE_CONTROL -DIFN_BAND_1536_CONTROL -DIFN_BAND_WRITE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fp8-source.o: test/nano_fp8_source.cu src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_DYNAMIC_WARP_CONTROL -DIFN_FP8_SOURCE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fp8-power.o: test/nano_fp8_source.cu src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_DYNAMIC_WARP_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fp8-curve.o: test/nano_fp8_source.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_DYNAMIC_WARP_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -DIFN_MX8_WRITE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fp8-round.o: test/nano_fp8_source.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_DYNAMIC_WARP_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_FP8_ROUND_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fp8-stage.o: test/nano_fp8_source.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_DYNAMIC_WARP_CONTROL -DIFN_FP8_SOURCE_CONTROL -DIFN_FP8_POWER_CONTROL -DIFN_FP8_CURVE_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_FP8_ROUND_CONTROL -DIFN_FP8_STAGE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fp8-source: $(BUILD_DIR)/nano-fp8-source.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -lstdc++ -o $@
$(BUILD_DIR)/nano-fp8-power: $(BUILD_DIR)/nano-fp8-power.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -lstdc++ -o $@
$(BUILD_DIR)/nano-fp8-curve: $(BUILD_DIR)/nano-fp8-curve.o $(BUILD_DIR)/curve-scaled.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -lstdc++ -o $@
$(BUILD_DIR)/nano-fp8-round: $(BUILD_DIR)/nano-fp8-round.o $(BUILD_DIR)/round-scaled.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -lstdc++ -o $@
$(BUILD_DIR)/nano-fp8-stage: $(BUILD_DIR)/nano-fp8-stage.o $(BUILD_DIR)/stage-fp8-scaled.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -lstdc++ -o $@
$(BUILD_DIR)/nano-finite.o: test/nano_finite.cu src/engine/ordered/bf16_band.h src/engine/ordered/scaled.h src/engine/ordered/residual.h cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/core/ordered/gdp_types.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_GDP_TILE_CONTROL -DIFN_BAND_1536_CONTROL -DIFN_BAND_WRITE_CONTROL -DIFN_MX8_WRITE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-finite-gdp.o: test/nano_finite.cu src/engine/ordered/bf16_band.h src/engine/ordered/scaled.h src/engine/ordered/residual.h cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/core/ordered/gdp_types.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FINITE_WRITE_CONTROL -DIFN_GDP_TILE_CONTROL -DIFN_BAND_1536_CONTROL -DIFN_BAND_WRITE_CONTROL -DIFN_MX8_WRITE_CONTROL -DIFN_GDP_FUSE_CONTROL -DIFN_GDP_PROLOGUE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-finite: $(BUILD_DIR)/nano-finite.o $(BUILD_DIR)/finite-scaled.o $(BUILD_DIR)/finite-band.o $(BUILD_DIR)/read-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-finite-gdp: $(BUILD_DIR)/nano-finite-gdp.o $(BUILD_DIR)/finite-scaled.o $(BUILD_DIR)/finite-band.o $(BUILD_DIR)/read-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

$(BUILD_DIR)/write-bf16-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_SHAPE_CONTROL -DIFN_BAND_1536_CONTROL -DIFN_BAND_WRITE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-write.o: test/nano_bf16_band.cu src/engine/ordered/residual.h cuda/bf16_band.cuh src/engine/ordered/bf16_band.h cuda/spark_bf16.cuh src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_1536_CONTROL -DIFN_BAND_WRITE_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MIX_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-write: $(BUILD_DIR)/nano-bf16-write.o $(BUILD_DIR)/write-bf16-band.o $(BUILD_DIR)/read-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/output-bf16-band.o: src/cuda/checked_bf16_band.cu cuda/bf16_band.cuh cuda/bf16_band_pack.cuh src/engine/ordered/bf16_band.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BAND_SHAPE_CONTROL -DIFN_BAND_1536_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-bf16-band-unrolled: $(BUILD_DIR)/nano-bf16-band.o $(BUILD_DIR)/unrolled-bf16-band.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(BUILD_DIR)/unrolled-bf16-band.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

$(BUILD_DIR)/nano-carry-factors.o: test/nano_carry_factors.cu cuda/ordered_gdp.cuh cuda/ordered_math.cuh src/core/ordered/gdp_types.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_GDP_WIDE_CONTROL -DIFN_GDP_CARRY_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-carry-factors: $(BUILD_DIR)/nano-carry-factors.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

NANO_GDP_CONTROL = src/engine/nemochonk/gdp_step.c src/engine/nemochonk/history.c src/engine/nemochonk/gdp_weights.c src/engine/nemochonk/residual_step.c src/engine/nemochonk/scaled_step.c $(NANO_BLOCK)
$(BUILD_DIR)/nano-gdp-cuda.o: test/nano_gdp_cuda.cu src/engine/nemochonk/scaled_step.h src/engine/ordered/scaled.h src/engine/nemochonk/residual_step.h src/engine/ordered/residual.h src/engine/nemochonk/gdp_step.h src/engine/ordered/checked.h src/core/ordered/gdp_types.h cuda/ordered_bf16.cuh src/cuda/ordered_bf16.hpp src/engine/nemochonk/gdp_weights.h src/engine/nemochonk/history.h src/core/state_layout.h src/cuda_abi.h src/cuda/ordered_gdp.hpp cuda/ordered_gdp.cuh cuda/ordered_math.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-gdp-cuda: $(BUILD_DIR)/nano-gdp-cuda.o $(BUILD_DIR)/checked-ordered.o $(BUILD_DIR)/checked-residual.o $(BUILD_DIR)/checked-scaled.o $(NANO_GDP_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_GDP_CONTROL) $< $(BUILD_DIR)/checked-ordered.o $(BUILD_DIR)/checked-residual.o $(BUILD_DIR)/checked-scaled.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-gdp-cuda-check
nano-gdp-cuda-check: $(BUILD_DIR)/nano-gdp-cuda
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

$(BUILD_DIR)/index-warp-sparse.o $(BUILD_DIR)/head-sparse.o $(BUILD_DIR)/bitonic-sparse.o: cuda/spark_select.cuh
$(BUILD_DIR)/index-warp-sparse.o $(BUILD_DIR)/head-sparse.o $(BUILD_DIR)/bitonic-sparse.o $(BUILD_DIR)/bf16-p.o $(BUILD_DIR)/wide-sparse.o $(BUILD_DIR)/checked-sparse.o: src/cuda/checked_sparse.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(if $(filter index-warp-sparse.o,$(@F)),-DIFN_INDEX_WARP_CONTROL) $(if $(filter index-warp-sparse.o head-sparse.o,$(@F)),-DIFN_SPARSE_HEAD_CONTROL) $(if $(filter index-warp-sparse.o head-sparse.o bitonic-sparse.o,$(@F)),-DIFN_INDEX_BITONIC_CONTROL) $(if $(filter wide-sparse.o,$(@F)),-DIFN_SPARSE_WIDE_CONTROL) $(if $(filter bf16-p.o,$(@F)),-DIFN_SPARSE_BF16_P_CONTROL) -Iinclude -c $< -o $@
NANO_HISTORY = $(NANO_MODEL) src/engine/nemochonk/history.c
NANO_DEVICE_SPARSE = $(NANO_SPARSE) $(NANO_HISTORY) src/engine/nemochonk/sparse_step.c
$(BUILD_DIR)/nano-sparse-cuda.o: test/nano_sparse_cuda.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/engine/nemochonk/history.h src/engine/nemochonk/sparse_step.h src/cuda_abi.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-sparse-cuda: $(BUILD_DIR)/nano-sparse-cuda.o $(BUILD_DIR)/checked-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/checked-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-sparse-grid.o: test/nano_sparse_grid.cu src/platform/host_clock.h src/core/sha256.h src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/engine/nemochonk/history.h src/engine/nemochonk/sparse_step.h src/cuda_abi.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-sparse-grid: $(BUILD_DIR)/nano-sparse-grid.o $(BUILD_DIR)/checked-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/checked-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-bitonic-grid: $(BUILD_DIR)/nano-sparse-grid.o $(BUILD_DIR)/bitonic-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/bitonic-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-bitonic-cuda: $(BUILD_DIR)/nano-sparse-cuda.o $(BUILD_DIR)/bitonic-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/bitonic-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/fused-head-sparse.o: src/cuda/checked_sparse.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh cuda/spark_select.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_INDEX_WARP_CONTROL -DIFN_SPARSE_HEAD_CONTROL -DIFN_INDEX_BITONIC_CONTROL -DIFN_SPARSE_FUSE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/context-head-sparse.o: src/cuda/checked_sparse.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh cuda/spark_select.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_INDEX_WARP_CONTROL -DIFN_SPARSE_HEAD_CONTROL -DIFN_INDEX_BITONIC_CONTROL -DIFN_SPARSE_FUSE_CONTROL -DIFN_SPARSE_SHORT_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/parity-context-head-sparse.o: src/cuda/checked_sparse.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh cuda/spark_select.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config src/engine/ordered/replay.h src/cuda/sparse_replay.hpp
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_INDEX_WARP_CONTROL -DIFN_SPARSE_HEAD_CONTROL -DIFN_INDEX_BITONIC_CONTROL -DIFN_SPARSE_FUSE_CONTROL -DIFN_SPARSE_SHORT_CONTROL -DIFN_PARITY_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/fixed-context-head-sparse.o: src/cuda/checked_sparse.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh cuda/spark_select.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config src/engine/ordered/replay.h src/cuda/sparse_replay.hpp
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_INDEX_WARP_CONTROL -DIFN_SPARSE_HEAD_CONTROL -DIFN_INDEX_BITONIC_CONTROL -DIFN_SPARSE_FUSE_CONTROL -DIFN_SPARSE_SHORT_CONTROL -DIFN_PARITY_CONTROL -DIFN_FIXED_REPLAY_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/tree-context-head-sparse.o: src/cuda/checked_sparse.cu src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/sparse_tree.cuh cuda/ordered_math.cuh cuda/spark_select.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config src/engine/ordered/replay.h src/cuda/sparse_replay.hpp
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_INDEX_WARP_CONTROL -DIFN_SPARSE_HEAD_CONTROL -DIFN_INDEX_BITONIC_CONTROL -DIFN_SPARSE_FUSE_CONTROL -DIFN_SPARSE_SHORT_CONTROL -DIFN_PARITY_CONTROL -DIFN_FIXED_REPLAY_CONTROL -DIFN_TREE_ATTENTION_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fixed-grid.o: test/nano_sparse_grid.cu src/platform/host_clock.h src/core/sha256.h src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/engine/nemochonk/history.h src/engine/nemochonk/sparse_step.h src/cuda_abi.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_FIXED_REPLAY_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-fixed-grid: $(BUILD_DIR)/nano-fixed-grid.o $(BUILD_DIR)/fixed-context-head-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/fixed-context-head-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-fused-head-grid: $(BUILD_DIR)/nano-sparse-grid.o $(BUILD_DIR)/fused-head-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/fused-head-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-context-head-grid: $(BUILD_DIR)/nano-sparse-grid.o $(BUILD_DIR)/context-head-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/context-head-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-clock-grid.o: test/nano_sparse_grid.cu src/platform/host_clock.h src/core/sha256.h src/core/ordered/sparse_types.h src/engine/ordered/sparse.h src/engine/nemochonk/history.h src/engine/nemochonk/sparse_step.h src/cuda_abi.h src/cuda/ordered_sparse.hpp cuda/ordered_sparse.cuh cuda/ordered_math.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_SPARSE_HEAD_CONTROL -DIFN_SPARSE_FUSE_CONTROL -DIFN_SPARSE_CLOCK_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-clock-grid: $(BUILD_DIR)/nano-clock-grid.o $(BUILD_DIR)/fused-head-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/fused-head-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-index-warp-grid: $(BUILD_DIR)/nano-sparse-grid.o $(BUILD_DIR)/index-warp-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/index-warp-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-head-grid: $(BUILD_DIR)/nano-sparse-grid.o $(BUILD_DIR)/head-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/head-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-head-cuda: $(BUILD_DIR)/nano-sparse-cuda.o $(BUILD_DIR)/head-sparse.o $(BUILD_DIR)/nano_pins.inc $(NANO_DEVICE_SPARSE) $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -I$(BUILD_DIR) $(NANO_DEVICE_SPARSE) $< $(BUILD_DIR)/head-sparse.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-sparse-cuda-check
nano-sparse-cuda-check: $(BUILD_DIR)/nano-sparse-cuda $(BUILD_DIR)/nano-real$(EXE)
	$(PYTHON) -B test/nano_sparse_device.py $(BUILD_DIR)/nano-real$(EXE) "$(NANO_CHECKPOINT)" "$(CUDA_RUNTIME_PATH)" $<

.PHONY: nano-history-check
nano-check: nano-branch-check nano-replay-check
.PHONY: nano-replay-check
nano-replay-check: $(BUILD_DIR)/nano-replay$(EXE)
	$<
$(BUILD_DIR)/nano-replay$(EXE): test/nano_replay.c src/engine/ordered/replay.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$(LDFLAGS) $(LDLIBS),$@)

.PHONY: nano-branch-check
nano-branch-check: $(BUILD_DIR)/nano-branch$(EXE)
	$<
$(BUILD_DIR)/nano-branch$(EXE): test/nano_branch.c src/engine/ordered/branch.c src/engine/ordered/branch.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$< src/engine/ordered/branch.c,$(LDFLAGS) $(LDLIBS),$@)

nano-check: nano-history-check
nano-history-check: $(BUILD_DIR)/nano-history$(EXE)
	$<
$(BUILD_DIR)/nano-history$(EXE): test/nano_history.c $(NANO_HISTORY) src/engine/nemochonk/history.h src/engine/device_backend.h src/core/state_layout.h src/model/nemochonk/checkpoint.h $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< $(NANO_HISTORY) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

.PHONY: nano-resident-plan-check
nano-check: nano-resident-plan-check
NANO_PLAN_TESTS = $(BUILD_DIR)/nano-resident-plan$(EXE) $(BUILD_DIR)/nano-octet-aligned-plan$(EXE)
nano-resident-plan-check: $(NANO_PLAN_TESTS)
	$(BUILD_DIR)/nano-resident-plan$(EXE)
	$(BUILD_DIR)/nano-octet-aligned-plan$(EXE)
$(NANO_PLAN_TESTS): test/nano_resident_plan.c $(wildcard src/engine/nemochonk/*.h src/core/ordered/*.h src/model/nemochonk/*.h) $(NANO_HISTORY) src/engine/nemochonk/history.h src/engine/device_backend.h src/core/state_layout.h src/model/nemochonk/checkpoint.h $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(if $(filter nano-octet-aligned-%,$(@F)),-DIFN_NANO_VECTOR_LAYOUT -DIFN_BF16_OCTET_CONTROL) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< $(NANO_HISTORY) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

$(BUILD_DIR)/joint-experts.o $(BUILD_DIR)/unrolled-experts.o $(BUILD_DIR)/pair-experts.o $(BUILD_DIR)/four-experts.o $(BUILD_DIR)/r1-experts.o $(BUILD_DIR)/r2-experts.o: cuda/spark_bf16.cuh cuda/spark_route.cuh cuda/spark_mxfp4.cuh
$(BUILD_DIR)/vector-grouped-experts.o $(BUILD_DIR)/subgroup-experts.o: cuda/spark_mxfp4.cuh
$(BUILD_DIR)/octet-experts.o: cuda/spark_bf16.cuh cuda/spark_route.cuh
$(BUILD_DIR)/vector-grouped-experts.o $(BUILD_DIR)/grouped-experts.o $(BUILD_DIR)/parallel-experts.o: cuda/spark_route.cuh
$(BUILD_DIR)/joint-experts.o $(BUILD_DIR)/unrolled-experts.o $(BUILD_DIR)/pair-experts.o $(BUILD_DIR)/four-experts.o $(BUILD_DIR)/r1-experts.o $(BUILD_DIR)/r2-experts.o $(BUILD_DIR)/vector-grouped-experts.o $(BUILD_DIR)/grouped-experts.o $(BUILD_DIR)/parallel-experts.o $(BUILD_DIR)/octet-experts.o $(BUILD_DIR)/bf16-warp-experts.o $(BUILD_DIR)/subgroup-experts.o $(BUILD_DIR)/warp-experts.o $(BUILD_DIR)/weight-experts.o $(BUILD_DIR)/matched-experts.o $(BUILD_DIR)/bf16-sum.o $(BUILD_DIR)/tree-route.o $(BUILD_DIR)/f32-experts.o $(BUILD_DIR)/checked-experts.o: src/cuda/checked_experts.cu src/engine/ordered/experts.h src/core/ordered/route_types.h src/cuda/ordered_expert.hpp cuda/ordered_expert.cuh src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_route.hpp cuda/ordered_route.cuh cuda/ordered_math.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(if $(filter pair-experts.o four-experts.o r1-experts.o r2-experts.o,$(@F)),-DIFN_MX4_PAIR_CONTROL) $(if $(filter four-experts.o r1-experts.o r2-experts.o,$(@F)),-DIFN_MX4_FOUR_CONTROL) $(if $(filter unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o,$(@F)),-DIFN_MX4_UNROLL_CONTROL) $(if $(filter f32-experts.o bf16-sum.o matched-experts.o,$(@F)),-DIFN_EXPERT_F32_CONTROL) $(if $(filter bf16-sum.o matched-experts.o,$(@F)),-DIFN_EXPERT_BF16_SUM_CONTROL) $(if $(filter tree-route.o matched-experts.o,$(@F)),-DIFN_ROUTE_TREE_CONTROL) $(if $(filter weight-experts.o,$(@F)),-DIFN_ROUTE_WEIGHT_CONTROL) $(if $(filter warp-experts.o bf16-warp-experts.o parallel-experts.o grouped-experts.o vector-grouped-experts.o joint-experts.o unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o octet-experts.o,$(@F)),-DIFN_MX4_WARP_CONTROL) $(if $(filter subgroup-experts.o vector-grouped-experts.o joint-experts.o unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o,$(@F)),-DIFN_MX4_SUBGROUP_CONTROL) $(if $(filter bf16-warp-experts.o parallel-experts.o grouped-experts.o vector-grouped-experts.o joint-experts.o unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o octet-experts.o,$(@F)),-DIFN_BF16_WARP_CONTROL) $(if $(filter parallel-experts.o grouped-experts.o vector-grouped-experts.o joint-experts.o unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o octet-experts.o,$(@F)),-DIFN_ROUTE_PARALLEL_CONTROL) $(if $(filter octet-experts.o joint-experts.o unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o,$(@F)),-DIFN_BF16_OCTET_CONTROL) $(if $(filter grouped-experts.o vector-grouped-experts.o joint-experts.o unrolled-experts.o pair-experts.o four-experts.o r1-experts.o r2-experts.o,$(@F)),-DIFN_MX4_GROUP_CONTROL) $(IFN_ROUTE_FLAGS) -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-route-cuda.o: test/nano_route_cuda.cu src/engine/nemochonk/route_step.h src/engine/ordered/experts.h src/core/ordered/route_types.h src/cuda/ordered_expert.hpp cuda/ordered_expert.cuh src/cuda/ordered_mx.hpp cuda/ordered_mx.cuh src/cuda/ordered_route.hpp cuda/ordered_route.cuh cuda/ordered_math.cuh src/cuda/ordered_bf16.hpp cuda/ordered_bf16.cuh $(NANO_CPU_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
NANO_ROUTE_CONTROL = src/engine/nemochonk/route_step.c $(sort $(NANO_TEXT) $(NANO_ROUTED))
$(BUILD_DIR)/nano-route-cuda: $(BUILD_DIR)/nano-route-cuda.o $(BUILD_DIR)/checked-experts.o $(BUILD_DIR)/checked-ordered.o $(NANO_ROUTE_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_ROUTE_CONTROL) $< $(BUILD_DIR)/checked-experts.o $(BUILD_DIR)/checked-ordered.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-parallel-cuda: $(BUILD_DIR)/nano-route-cuda.o $(BUILD_DIR)/parallel-experts.o $(BUILD_DIR)/warp-gdp.o $(NANO_ROUTE_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_ROUTE_CONTROL) $< $(BUILD_DIR)/parallel-experts.o $(BUILD_DIR)/warp-gdp.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-weight-route-cuda: $(BUILD_DIR)/nano-route-cuda.o $(BUILD_DIR)/weight-experts.o $(BUILD_DIR)/checked-ordered.o $(NANO_ROUTE_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_ROUTE_CONTROL) $< $(BUILD_DIR)/weight-experts.o $(BUILD_DIR)/checked-ordered.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-route-cuda-check
nano-route-cuda-check: $(BUILD_DIR)/nano-route-cuda
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

.PHONY: nano-launch-check
nano-history-check: nano-launch-check
nano-launch-check: $(BUILD_DIR)/nano-launch$(EXE) $(BUILD_DIR)/nano-join-launch$(EXE)
	$(BUILD_DIR)/nano-launch$(EXE)
	$(BUILD_DIR)/nano-join-launch$(EXE)
$(BUILD_DIR)/nano-join-launch$(EXE) $(BUILD_DIR)/nano-launch$(EXE): test/nano_launch.c src/engine/nemochonk/sparse_step.c src/engine/nemochonk/sparse_step.h src/engine/ordered/sparse.h src/core/ordered/sparse_types.h src/engine/nemochonk/gdp_step.c src/engine/nemochonk/gdp_step.h src/engine/nemochonk/gdp_weights.h src/engine/nemochonk/history.h src/engine/ordered/checked.h src/core/ordered/gdp_types.h $(NANO_HISTORY) $(BUILD_DIR)/nano_pins.inc $(HOST_STATIC) $(BUILD_DIR)/config
	$(call ifn_program,$(CC),$(CPPFLAGS) $(if $(filter nano-join-launch$(EXE),$(@F)),-DIFN_GDP_JOIN_CONTROL) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS),$< src/engine/nemochonk/sparse_step.c src/engine/nemochonk/gdp_step.c $(NANO_HISTORY) $(HOST_STATIC),$(LDFLAGS) $(LDLIBS),$@)

$(BUILD_DIR)/checked-argmax.o: src/cuda/checked_argmax.cu cuda/ordered_argmax.cuh src/engine/ordered/argmax.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/status-argmax.o: src/cuda/checked_argmax.cu cuda/ordered_argmax.cuh src/engine/ordered/argmax.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_STATUS_PICK_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-argmax: test/nano_argmax.c src/engine/ordered/argmax.h src/platform/host_clock.h $(BUILD_DIR)/checked-argmax.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(BUILD_DIR)/checked-argmax.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-status-argmax: test/nano_argmax.c src/engine/ordered/argmax.h src/platform/host_clock.h $(BUILD_DIR)/status-argmax.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_STATUS_PICK_CONTROL $< $(BUILD_DIR)/status-argmax.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/span-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-norm-span: $(BUILD_DIR)/span-residual.o
$(BUILD_DIR)/mix-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_MIX_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mix-rms: test/nano_mix_rms.c src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/mix-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_MIX_RMS_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/read-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/register-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/spanlong-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/b1-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -DIFN_TREE_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-sparse-tree.o: test/nano_sparse_tree.cu src/engine/device_cuda.h src/engine/device_backend.h src/core/ordered/sparse_types.h cuda/sparse_tree.cuh cuda/ordered_sparse.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_SPARSE_HEAD_CONTROL -DIFN_SPARSE_FUSE_CONTROL -DIFN_FIXED_REPLAY_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-sparse-tree: $(BUILD_DIR)/nano-sparse-tree.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-route-band.o: test/nano_route_band.cu cuda/bf16_band.cuh cuda/spark_bf16.cuh cuda/ordered_bf16.cuh src/cuda/ordered_bf16.hpp src/engine/ordered/bf16_band.h src/engine/device_cuda.h $(NANO_TEXT_HEADERS) $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_BF16_OCTET_CONTROL -DIFN_BF16_WARP_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-route-band: $(BUILD_DIR)/nano-route-band.o $(BUILD_DIR)/checked-bf16-band.o $(NANO_TEXT) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_TEXT) $< $(BUILD_DIR)/checked-bf16-band.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-route-ops.o: test/nano_route_ops.cu src/engine/device_cuda.h src/engine/device_backend.h cuda/route_merge.cuh cuda/spark_route.cuh src/core/ordered/route_types.h cuda/weighted_rms.cuh cuda/ordered_expert.cuh cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_TREE_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-route-ops: $(BUILD_DIR)/nano-route-ops.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-rms-tree.o: test/nano_rms_tree.cu src/engine/device_cuda.h src/engine/device_backend.h src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -DIFN_TREE_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-rms-tree: $(BUILD_DIR)/nano-rms-tree.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $< $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/eight-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -DIFN_RMS_EIGHT_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/latent-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_RMS_LATENT_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/variance-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_RMS_VARIANCE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mix-read: test/nano_mix_rms.c src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/read-residual.o $(BUILD_DIR)/triplet-scaled.o src/engine/ordered/scaled.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MX8_WRITE_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mix-register: test/nano_mix_rms.c src/core/sha256.h src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/register-residual.o $(BUILD_DIR)/triplet-scaled.o src/engine/ordered/scaled.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_RMS_ROW_PROBE -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MX8_WRITE_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mix-spanlong: test/nano_mix_rms.c src/core/sha256.h src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/spanlong-residual.o $(BUILD_DIR)/triplet-scaled.o src/engine/ordered/scaled.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_RMS_ROW_PROBE -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MX8_WRITE_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mix-eight: test/nano_mix_rms.c src/core/sha256.h src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/eight-residual.o $(BUILD_DIR)/triplet-scaled.o src/engine/ordered/scaled.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_RMS_ROW_PROBE -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MX8_WRITE_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mix-latent: test/nano_mix_rms.c src/core/sha256.h src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/latent-residual.o $(BUILD_DIR)/triplet-scaled.o src/engine/ordered/scaled.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_RMS_ROW_PROBE -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MX8_WRITE_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mix-variance: test/nano_mix_rms.c src/core/sha256.h src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/variance-residual.o $(BUILD_DIR)/triplet-scaled.o src/engine/ordered/scaled.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_RMS_ROW_PROBE -DIFN_MIX_REGISTER_CONTROL -DIFN_MIX_RMS_CONTROL -DIFN_PREPARED_READ_CONTROL -DIFN_MX8_WRITE_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/half-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_MIX_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mix-half: test/nano_mix_rms.c src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/half-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_MIX_RMS_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/rms-wide-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_MIX_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mix-wide: test/nano_mix_rms.c src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/rms-wide-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_MIX_RMS_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/long-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -DIFN_RMS_HALF_CONTROL -DIFN_RMS_FULL_WARP_CONTROL -DIFN_RMS_LONG_SEED_CONTROL -DIFN_MIX_RMS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mix-long: test/nano_mix_rms.c src/engine/ordered/residual.h src/platform/host_clock.h src/engine/device_backend.h src/engine/device_cuda.h $(BUILD_DIR)/long-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) -DIFN_MIX_RMS_CONTROL $< $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/seed-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_RMS_WARP_CONTROL -DIFN_NORM_QUAD_CONTROL -DIFN_RMS_CHUNK_CONTROL -DIFN_RMS_SPAN_CONTROL -DIFN_RMS_SEED_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-norm-seed: $(BUILD_DIR)/seed-residual.o
$(BUILD_DIR)/nano-norm-stage: $(BUILD_DIR)/stage-residual.o
$(BUILD_DIR)/nano-norm-quad: $(BUILD_DIR)/quad-residual.o
$(BUILD_DIR)/nano-norm-chunk: $(BUILD_DIR)/chunk-residual.o
$(BUILD_DIR)/nano-norm-stage $(BUILD_DIR)/nano-norm-quad $(BUILD_DIR)/nano-norm-chunk $(BUILD_DIR)/nano-norm-span $(BUILD_DIR)/nano-norm-seed: test/nano_norm_grid.c src/engine/ordered/residual.h src/cpu/nemochonk/round.h src/platform/host_clock.h $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) test/nano_norm_grid.c $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/chunk-residual.o $(BUILD_DIR)/quad-residual.o $(BUILD_DIR)/stage-residual.o $(BUILD_DIR)/warp-residual.o $(BUILD_DIR)/paired-residual.o $(BUILD_DIR)/packed-residual.o $(BUILD_DIR)/tree-residual.o $(BUILD_DIR)/wide-residual.o $(BUILD_DIR)/checked-residual.o: src/cuda/checked_residual.cu src/engine/ordered/residual.h cuda/ordered_residual.cuh cuda/ordered_math.cuh $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(if $(filter warp-residual.o stage-residual.o quad-residual.o chunk-residual.o,$(@F)),-DIFN_RMS_WARP_CONTROL) $(if $(filter quad-residual.o chunk-residual.o,$(@F)),-DIFN_NORM_QUAD_CONTROL) $(if $(filter chunk-residual.o,$(@F)),-DIFN_RMS_CHUNK_CONTROL) $(if $(filter stage-residual.o,$(@F)),-DIFN_RMS_STAGE_CONTROL) $(if $(filter wide-residual.o,$(@F)),-DIFN_RESIDUAL_WIDE_CONTROL) $(if $(filter tree-residual.o paired-residual.o,$(@F)),-DIFN_RMS_PAIRWISE_CONTROL) $(if $(filter packed-residual.o paired-residual.o,$(@F)),-DIFN_RESIDUAL_PACKED_CONTROL) -Iinclude -c $< -o $@

$(BUILD_DIR)/nano-mx8-write.o: test/nano_mx8_rows.cu cuda/mxfp8_project.cuh cuda/spark_mxfp8.cuh cuda/ordered_residual.cuh cuda/ordered_math.cuh src/engine/ordered/residual.h src/engine/ordered/scaled.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX8_WRITE_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mx8-write: $(BUILD_DIR)/nano-mx8-write.o $(BUILD_DIR)/write-scaled.o $(BUILD_DIR)/half-residual.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mx8-inputs.o: test/nano_mx8_rows.cu src/engine/ordered/scaled.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX8_INPUTS_CONTROL -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mx8-inputs: $(BUILD_DIR)/nano-mx8-inputs.o $(BUILD_DIR)/inputs-scaled.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-mx8-rows.o: test/nano_mx8_rows.cu src/engine/ordered/scaled.h src/platform/host_clock.h src/engine/device_cuda.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -Iinclude -c $< -o $@
$(BUILD_DIR)/nano-mx8-base: $(BUILD_DIR)/dynamic-scaled.o
$(BUILD_DIR)/nano-mx8-fused: $(BUILD_DIR)/fused-scaled.o
$(BUILD_DIR)/nano-mx8-pair: $(BUILD_DIR)/pair-scaled.o
$(BUILD_DIR)/nano-mx8-base $(BUILD_DIR)/nano-mx8-fused $(BUILD_DIR)/nano-mx8-pair: $(BUILD_DIR)/nano-mx8-rows.o $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(filter %.o,$^) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/triplet-scaled.o $(BUILD_DIR)/write-scaled.o: cuda/ordered_residual.cuh
$(BUILD_DIR)/inputs-scaled.o $(BUILD_DIR)/fused-scaled.o $(BUILD_DIR)/pair-scaled.o $(BUILD_DIR)/triplet-scaled.o $(BUILD_DIR)/write-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp cuda/spark_mxfp8.cuh cuda/mxfp8_project.cuh $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false -DIFN_MX8_VECTOR_CONTROL -DIFN_DYNAMIC_WARP_CONTROL -DIFN_MX8_PROJECT_CONTROL $(if $(filter inputs-scaled.o,$(@F)),-DIFN_MX8_INPUTS_CONTROL) $(if $(filter inputs-scaled.o pair-scaled.o triplet-scaled.o write-scaled.o,$(@F)),-DIFN_MX8_PAIR_CONTROL) $(if $(filter triplet-scaled.o write-scaled.o,$(@F)),-DIFN_MX8_WRITE_CONTROL) $(if $(filter triplet-scaled.o,$(@F)),-DIFN_MX8_TRIPLET_CONTROL) -Iinclude -c $< -o $@
$(BUILD_DIR)/dynamic-scaled.o $(BUILD_DIR)/vector-scaled.o: cuda/spark_mxfp8.cuh
$(BUILD_DIR)/ordered-dynamic-scaled.o $(BUILD_DIR)/dynamic-scaled.o $(BUILD_DIR)/vector-scaled.o $(BUILD_DIR)/warp-scaled.o $(BUILD_DIR)/wide-scaled.o $(BUILD_DIR)/checked-scaled.o: src/cuda/checked_scaled.cu src/engine/ordered/scaled.h cuda/ordered_scaled.cuh cuda/ordered_mx.cuh src/cuda/ordered_mx.hpp $(BUILD_DIR)/config cuda/ordered_math.cuh
	$(NVCC) $(filter-out --use_fast_math,$(CUDAFLAGS)) $(CUDA_TARGET_FLAGS) --fmad=false --ftz=false $(if $(filter wide-scaled.o,$(@F)),-DIFN_SCALED_WIDE_CONTROL) $(if $(filter warp-scaled.o ordered-dynamic-scaled.o,$(@F)),-DIFN_MX8_WARP_CONTROL) $(if $(filter vector-scaled.o dynamic-scaled.o,$(@F)),-DIFN_MX8_VECTOR_CONTROL) $(if $(filter dynamic-scaled.o ordered-dynamic-scaled.o,$(@F)),-DIFN_DYNAMIC_WARP_CONTROL) -Iinclude -c $< -o $@

NANO_DEVICE_ATTENTION = src/engine/nemochonk/history.c src/engine/nemochonk/attention_step.c src/engine/nemochonk/sparse_step.c src/engine/nemochonk/residual_step.c src/engine/nemochonk/scaled_step.c
NANO_ATTENTION_OBJECTS = $(BUILD_DIR)/checked-ordered.o $(BUILD_DIR)/checked-residual.o $(BUILD_DIR)/checked-scaled.o $(BUILD_DIR)/checked-sparse.o
NANO_ATTENTION_CONTROL = $(NANO_DEVICE_ATTENTION) $(sort $(NANO_TEXT) $(NANO_RESIDUAL) $(NANO_ATTENTION))
NANO_DEVICE_HEADERS = $(wildcard src/engine/nemochonk/*.h src/engine/ordered/*.h src/core/ordered/*.h) src/engine/device_backend.h src/engine/device_cuda.h src/cuda_abi.h
$(BUILD_DIR)/nano-attention-cuda: test/nano_attention_device.c $(NANO_ATTENTION_CONTROL) $(NANO_DEVICE_HEADERS) $(NANO_CPU_HEADERS) $(NANO_ATTENTION_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_ATTENTION_CONTROL) $(NANO_ATTENTION_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-attention-cuda-check
nano-attention-cuda-check: $(BUILD_DIR)/nano-attention-cuda
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

NANO_DEVICE_FORWARD = $(NANO_DEVICE_ATTENTION) src/engine/nemochonk/route_step.c src/engine/nemochonk/gdp_step.c src/engine/nemochonk/gdp_weights.c src/engine/nemochonk/forward.c
NANO_FORWARD_OBJECTS = $(NANO_ATTENTION_OBJECTS) $(BUILD_DIR)/checked-experts.o
NANO_DEVICE_LANE = $(NANO_DEVICE_FORWARD) src/engine/nemochonk/device_lane.c

$(BUILD_DIR)/nano-boundary: test/nano_boundary.c src/cpu/nemochonk/round.h src/cpu/nemochonk/sparse.h $(NANO_DEVICE_LANE) $(NANO_SPARSE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_FORWARD_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_SPARSE) $(NANO_TEXT) $(NANO_FORWARD_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-boundary-check
nano-boundary-check: $(BUILD_DIR)/nano-boundary
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

# Private, separate images. Never propagate the storage experiment to prerequisites.
NANO_SUBGROUP_FLAGS = -DIFN_NANO_RESIDENT_OUTPUT -DIFN_MX4_SUBGROUP_CONTROL -DIFN_NANO_RESIDENT_GDP
NANO_SUBGROUP_OBJECTS = $(NANO_ATTENTION_OBJECTS) $(BUILD_DIR)/subgroup-experts.o
NANO_WARP_FLAGS = -DIFN_NANO_RESIDENT_OUTPUT -DIFN_MX4_WARP_CONTROL \
    $(if $(filter-out nano-warp-%,$(@F)),-DIFN_NANO_RESIDENT_GDP) \
    $(if $(filter nano-feed-% nano-rbank-% nano-full-% nano-mx8-% nano-bf16-% nano-parallel-% nano-octet-% nano-grouped-%,$(@F)),-DIFN_NANO_RESIDENT_FEED) \
    $(if $(filter nano-rbank-% nano-full-% nano-mx8-% nano-bf16-% nano-parallel-% nano-octet-% nano-grouped-%,$(@F)),-DIFN_NANO_RESIDENT_ROUTE) \
    $(if $(filter nano-full-% nano-mx8-% nano-bf16-% nano-parallel-% nano-octet-% nano-grouped-%,$(@F)),-DIFN_NANO_ALL_WEIGHTS)
NANO_CONSTANTS = src/engine/nemochonk/constants.c
$(BUILD_DIR)/nano-full-lane $(BUILD_DIR)/nano-full-tasks-chat $(BUILD_DIR)/nano-full-chat $(BUILD_DIR)/nano-full-benchmark: $(NANO_CONSTANTS)
NANO_WARP_OBJECTS = $(NANO_ATTENTION_OBJECTS) $(BUILD_DIR)/warp-experts.o
NANO_MX8_OBJECTS = $(subst checked-scaled.o,warp-scaled.o,$(NANO_WARP_OBJECTS))
NANO_BF16_OBJECTS = $(subst checked-ordered.o,warp-gdp.o,$(subst warp-experts.o,bf16-warp-experts.o,$(NANO_MX8_OBJECTS)))
NANO_PARALLEL_OBJECTS = $(subst bf16-warp-experts.o,parallel-experts.o,$(NANO_BF16_OBJECTS))
NANO_OCTET_OBJECTS = $(subst warp-gdp.o,octet-gdp.o,$(subst parallel-experts.o,octet-experts.o,$(NANO_PARALLEL_OBJECTS)))
NANO_GROUPED_OBJECTS = $(subst parallel-experts.o,grouped-experts.o,$(NANO_PARALLEL_OBJECTS))
NANO_JOINT_FLAGS = -DIFN_NANO_VECTOR_TRIAL -DIFN_MX4_VECTOR_BATCH -DIFN_MX8_VECTOR_CONTROL \
    -DIFN_BF16_OCTET_CONTROL -DIFN_RMS_WARP_CONTROL -DIFN_INDEX_BITONIC_CONTROL -DIFN_SPARSE_HEAD_CONTROL
NANO_VECTOR_FLAGS = $(if $(filter $(NANO_ATTENTION_TRIAL)%,$@),-DIFN_TREE_ATTENTION_CONTROL) $(if $(filter $(NANO_R1_TRIAL)% $(NANO_COMBINED_TRIAL)%,$@),-DIFN_WEIGHTED_RMS_CONTROL) $(if $(filter $(NANO_TREE_TRIAL)%,$@),-DIFN_TREE_RMS_CONTROL) $(if $(filter $(NANO_FIXED_TRIAL)%,$@),-DIFN_FIXED_REPLAY_CONTROL) $(if $(filter $(NANO_PARITY_TRIAL)%,$@),-DIFN_PARITY_CONTROL) $(if $(filter $(NANO_FUSE_GDP_TRIAL)%,$@),-DIFN_GDP_FUSE_CONTROL) $(if $(filter $(NANO_STATUS_PICK_TRIAL)%,$@),-DIFN_STATUS_PICK_CONTROL) $(if $(filter $(NANO_STAGE_FP8_TRIAL)%,$@),-DIFN_FP8_STAGE_CONTROL) $(if $(filter $(NANO_ROUND_TRIAL)%,$@),-DIFN_FP8_ROUND_CONTROL) $(if $(filter $(NANO_CURVE_TRIAL)%,$@),-DIFN_FP8_CURVE_CONTROL) $(if $(filter $(NANO_SOURCE_TRIAL)%,$@),-DIFN_FP8_SOURCE_CONTROL) $(if $(filter $(NANO_FINITE_TRIAL)%,$@),-DIFN_FINITE_WRITE_CONTROL) $(if $(filter $(NANO_BAND_WRITE_TRIAL)%,$@),-DIFN_BAND_WRITE_CONTROL) $(if $(filter $(NANO_READ_TRIAL)%,$@),-DIFN_PREPARED_READ_CONTROL) \
    $(if $(filter $(NANO_QKV_TRIAL)%,$@),-DIFN_MX8_TRIPLET_CONTROL) \
    $(if $(filter $(NANO_ALL_WRITE_TRIAL)%,$@),-DIFN_MX8_ATTENTION_WRITE_CONTROL) \
    $(if $(filter $(NANO_CROSS_LANE),$@),-DIFN_TEST_RESIDUAL_CROSS) \
    $(if $(filter $(NANO_WRITE_TRIAL)%,$@),-DIFN_MX8_WRITE_CONTROL) \
    $(if $(filter $(NANO_FORK_TRIAL)%,$@),-DIFN_ROUTE_FORK_CONTROL) \
    $(if $(filter $(NANO_DUAL_TRIAL)%,$@),-DIFN_MIX_PAIR_CONTROL) \
    $(if $(filter $(NANO_SHORT_TRIAL)counters-benchmark,$@),-DIFN_NANO_COUNTER_RANGE -isystem $(CUDA_ROOT)/include) \
    $(if $(filter $(NANO_SHORT_TRIAL)%,$@),-DIFN_BAND_1536_CONTROL) $(if $(filter $(NANO_MIX_TRIAL)%,$@),-DIFN_MIX_RMS_CONTROL) $(if $(filter nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-%,$(@F)),-DIFN_BAND_HEAD_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-%,$(@F)),-DIFN_BAND_GDP_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-sparse-quad-pick-split-%,$(@F)),-DIFN_SPLIT_PICK_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-%,$(@F)),-DIFN_MX8_GDP_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-%,$(@F)),-DIFN_MX8_HEAD_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-sparse-quad-pick-%,$(@F)),-DIFN_DEVICE_GREEDY_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-sparse-%,$(@F)),-DIFN_SPARSE_STATUS_CONTROL) \
    $(if $(filter nano-grouped-joint-join-indexed-%,$(@F)),-DIFN_MX4_INDEXED_CONTROL) \
    $(if $(filter nano-grouped-joint-join-% nano-grouped-rms-join-%,$(@F)),-DIFN_GDP_JOIN_CONTROL) \
    $(if $(filter nano-grouped-a8-lane nano-grouped-joint-a8-lane,$(@F)),-DIFN_EXPERT_GROUP_A8_CONTROL) \
    $(if $(filter nano-grouped-joint-%,$(@F)),$(NANO_JOINT_FLAGS)) \
    $(if $(filter nano-grouped-vector8-%,$(@F)),-DIFN_MX8_VECTOR_CONTROL) \
    $(if $(filter nano-grouped-rms-%,$(@F)),-DIFN_RMS_WARP_CONTROL) $(if $(filter nano-grouped-vector-%,$(@F)),-DIFN_MX4_VECTOR_BATCH) $(if $(filter nano-octet-aligned-%,$(@F)),-DIFN_NANO_VECTOR_LAYOUT) \
    $(if $(filter nano-grouped-index-% nano-grouped-head-% nano-grouped-rms-%,$(@F)),-DIFN_INDEX_BITONIC_CONTROL) \
    $(if $(filter nano-grouped-head-% nano-grouped-rms-%,$(@F)),-DIFN_SPARSE_HEAD_CONTROL) \
    $(if $(filter nano-grouped-%,$(@F)),-DIFN_MX4_GROUP_CONTROL) $(if $(filter nano-octet-%,$(@F)),-DIFN_BF16_OCTET_CONTROL) $(if $(filter nano-parallel-% nano-octet-% nano-grouped-%,$(@F)),-DIFN_ROUTE_PARALLEL_CONTROL) $(NANO_WARP_FLAGS) -DIFN_MX8_WARP_CONTROL $(if $(filter nano-bf16-% nano-parallel-% nano-octet-% nano-grouped-%,$(@F)),-DIFN_BF16_WARP_CONTROL)
NANO_VECTOR_OBJECTS = $(filter $(BUILD_DIR)/%.o,$^)
$(BUILD_DIR)/nano-mx8-lane $(BUILD_DIR)/nano-mx8-chat $(BUILD_DIR)/nano-mx8-benchmark: $(NANO_MX8_OBJECTS)
$(BUILD_DIR)/nano-bf16-lane $(BUILD_DIR)/nano-bf16-chat $(BUILD_DIR)/nano-bf16-benchmark: $(NANO_BF16_OBJECTS)
$(BUILD_DIR)/nano-parallel-lane $(BUILD_DIR)/nano-parallel-chat $(BUILD_DIR)/nano-parallel-benchmark: $(NANO_PARALLEL_OBJECTS)
$(BUILD_DIR)/nano-octet-lane $(BUILD_DIR)/nano-octet-chat $(BUILD_DIR)/nano-octet-benchmark: $(NANO_OCTET_OBJECTS)
$(BUILD_DIR)/nano-octet-aligned-lane $(BUILD_DIR)/nano-octet-aligned-chat $(BUILD_DIR)/nano-octet-aligned-benchmark: $(NANO_OCTET_OBJECTS)
NANO_JOINT_OBJECTS = $(BUILD_DIR)/octet-gdp.o $(BUILD_DIR)/warp-residual.o $(BUILD_DIR)/vector-scaled.o \
    $(BUILD_DIR)/head-sparse.o $(BUILD_DIR)/joint-experts.o
$(BUILD_DIR)/nano-grouped-joint-a8-lane $(BUILD_DIR)/nano-grouped-joint-lane $(BUILD_DIR)/nano-grouped-joint-benchmark: $(NANO_JOINT_OBJECTS)
NANO_STAGE_OBJECTS = $(subst warp-residual.o,stage-residual.o,$(NANO_JOINT_OBJECTS))
$(BUILD_DIR)/nano-grouped-joint-stage-lane $(BUILD_DIR)/nano-grouped-joint-stage-benchmark: $(NANO_STAGE_OBJECTS)
NANO_TILE_OBJECTS = $(subst octet-gdp.o,tile-gdp.o,$(NANO_STAGE_OBJECTS))
$(BUILD_DIR)/nano-grouped-joint-tile-lane $(BUILD_DIR)/nano-grouped-joint-tile-benchmark: $(NANO_TILE_OBJECTS)
NANO_DYNAMIC_OBJECTS = $(subst vector-scaled.o,dynamic-scaled.o,$(NANO_TILE_OBJECTS))
NANO_QUAD_OBJECTS = $(subst stage-residual.o,quad-residual.o,$(NANO_DYNAMIC_OBJECTS))
NANO_PACKED_BASE = $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-
NANO_SPAN_TRIAL = $(NANO_PACKED_BASE)pair-span-
$(addprefix $(NANO_SPAN_TRIAL),chat lane benchmark executor): $(subst joint-experts.o,pair-experts.o,$(subst quad-residual.o,span-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/checked-bf16-band.o
NANO_BAND_LOOP_TRIAL = $(NANO_PACKED_BASE)pair-span-loop-
$(addprefix $(NANO_BAND_LOOP_TRIAL),chat lane benchmark executor): $(subst joint-experts.o,pair-experts.o,$(subst quad-residual.o,span-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/unrolled-bf16-band.o
NANO_FOUR_TRIAL = $(NANO_PACKED_BASE)four-span-loop-
$(addprefix $(NANO_FOUR_TRIAL),chat lane benchmark executor): $(subst joint-experts.o,four-experts.o,$(subst quad-residual.o,span-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/unrolled-bf16-band.o
NANO_SHAPE_TRIAL = $(NANO_PACKED_BASE)four-span-shape-
$(addprefix $(NANO_SHAPE_TRIAL),chat lane benchmark executor): $(subst joint-experts.o,four-experts.o,$(subst quad-residual.o,span-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/shape-bf16-band.o
NANO_SEED_TRIAL = $(NANO_PACKED_BASE)four-seed-shape-
NANO_FUSED_TRIAL = $(NANO_SEED_TRIAL)fused-
NANO_PROJECT_TRIAL = $(NANO_SEED_TRIAL)project-
NANO_SEED_OBJECTS = $(subst joint-experts.o,four-experts.o,$(subst quad-residual.o,seed-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/shape-bf16-band.o
$(addprefix $(NANO_SEED_TRIAL),chat lane benchmark executor): $(NANO_SEED_OBJECTS)
$(addprefix $(NANO_FUSED_TRIAL),chat lane benchmark executor): $(subst dynamic-scaled.o,fused-scaled.o,$(NANO_SEED_OBJECTS))
$(addprefix $(NANO_PROJECT_TRIAL),chat lane benchmark executor): $(subst dynamic-scaled.o,pair-scaled.o,$(NANO_SEED_OBJECTS))
NANO_MIX_TRIAL = $(NANO_PROJECT_TRIAL)mix-
$(addprefix $(NANO_MIX_TRIAL),chat lane benchmark executor): $(subst seed-residual.o,mix-residual.o,$(subst dynamic-scaled.o,pair-scaled.o,$(NANO_SEED_OBJECTS)))
NANO_SHORT_TRIAL = $(NANO_MIX_TRIAL)short-
NANO_DUAL_TRIAL = $(NANO_SHORT_TRIAL)dual-
NANO_FORK_TRIAL = $(NANO_DUAL_TRIAL)fork-
NANO_FORK_OBJECTS = $(BUILD_DIR)/ordered-branch.o $(BUILD_DIR)/checked-branch.o
$(BUILD_DIR)/ordered-branch.o: src/engine/ordered/branch.c src/engine/ordered/branch.h src/engine/device_backend.h $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
$(BUILD_DIR)/checked-branch.o: src/cuda/checked_branch.c src/engine/ordered/branch.h src/engine/device_backend.h src/engine/device_cuda.h src/cuda_abi.h $(BUILD_DIR)/config
	$(call ifn_compile,$(CC),$(CPPFLAGS) $(CFLAGS) $(WARNFLAGS),$<,$@)
NANO_HALF_TRIAL = $(NANO_FORK_TRIAL)half-
NANO_SHORT_OBJECTS = $(subst shape-bf16-band.o,output-bf16-band.o,$(subst seed-residual.o,mix-residual.o,$(subst dynamic-scaled.o,pair-scaled.o,$(NANO_SEED_OBJECTS))))
$(addprefix $(NANO_HALF_TRIAL),chat lane benchmark executor) $(addprefix $(NANO_FORK_TRIAL),chat lane benchmark executor): $(NANO_FORK_OBJECTS)
$(addprefix $(NANO_HALF_TRIAL),chat lane benchmark executor): $(subst mix-residual.o,half-residual.o,$(NANO_SHORT_OBJECTS))
$(addprefix $(NANO_FORK_TRIAL),chat lane benchmark executor) $(addprefix $(NANO_DUAL_TRIAL),chat lane benchmark executor) $(addprefix $(NANO_SHORT_TRIAL),chat lane benchmark executor counters-benchmark): $(NANO_SHORT_OBJECTS)
NANO_CROSS_LANE = $(NANO_HALF_TRIAL)cross-lane
$(NANO_CROSS_LANE): $(NANO_FORK_OBJECTS) $(subst mix-residual.o,half-residual.o,$(NANO_SHORT_OBJECTS))
NANO_WRITE_TRIAL = $(NANO_HALF_TRIAL)write-
NANO_ALL_WRITE_TRIAL = $(NANO_WRITE_TRIAL)all-
$(addprefix $(NANO_ALL_WRITE_TRIAL),tasks-chat chat lane benchmark executor) $(addprefix $(NANO_WRITE_TRIAL),chat lane benchmark executor): $(NANO_FORK_OBJECTS) $(subst pair-scaled.o,write-scaled.o,$(subst mix-residual.o,half-residual.o,$(NANO_SHORT_OBJECTS)))
NANO_QKV_TRIAL = $(NANO_ALL_WRITE_TRIAL)qkv-
NANO_QKV_OBJECTS = $(NANO_FORK_OBJECTS) $(subst pair-scaled.o,triplet-scaled.o,$(subst mix-residual.o,half-residual.o,$(NANO_SHORT_OBJECTS)))
$(addprefix $(NANO_QKV_TRIAL),chat lane benchmark executor): $(NANO_QKV_OBJECTS)
NANO_INDEX_WARP_TRIAL = $(NANO_QKV_TRIAL)index-
NANO_INDEX_OBJECTS = $(subst head-sparse.o,index-warp-sparse.o,$(NANO_QKV_OBJECTS))
$(addprefix $(NANO_INDEX_WARP_TRIAL),chat lane benchmark executor): $(NANO_INDEX_OBJECTS)
NANO_READ_TRIAL = $(NANO_INDEX_WARP_TRIAL)read-
$(addprefix $(NANO_READ_TRIAL),chat lane benchmark executor): $(subst half-residual.o,read-residual.o,$(NANO_INDEX_OBJECTS))
NANO_BAND_WRITE_TRIAL = $(NANO_READ_TRIAL)store-
$(addprefix $(NANO_BAND_WRITE_TRIAL),chat lane benchmark executor): $(subst output-bf16-band.o,write-bf16-band.o,$(subst half-residual.o,read-residual.o,$(NANO_INDEX_OBJECTS)))
NANO_FINITE_TRIAL = $(NANO_BAND_WRITE_TRIAL)finite-
NANO_FINITE_OBJECTS = $(subst tile-gdp.o,finite-gdp.o,$(subst triplet-scaled.o,finite-scaled.o,$(subst output-bf16-band.o,finite-band.o,$(subst half-residual.o,read-residual.o,$(NANO_INDEX_OBJECTS)))))
$(addprefix $(NANO_FINITE_TRIAL),chat lane benchmark executor): $(NANO_FINITE_OBJECTS)
NANO_SOFTMAX_TRIAL = $(NANO_FINITE_TRIAL)softmax-
$(addprefix $(NANO_SOFTMAX_TRIAL),chat lane benchmark executor): $(subst index-warp-sparse.o,fused-head-sparse.o,$(NANO_FINITE_OBJECTS))
NANO_SOURCE_TRIAL = $(NANO_FINITE_TRIAL)source-
NANO_SOURCE_OBJECTS = $(subst finite-scaled.o,source-scaled.o,$(NANO_FINITE_OBJECTS))
$(addprefix $(NANO_SOURCE_TRIAL),chat lane benchmark executor): $(NANO_SOURCE_OBJECTS)
NANO_POWER_TRIAL = $(NANO_SOURCE_TRIAL)power-
NANO_POWER_OBJECTS = $(subst source-scaled.o,power-scaled.o,$(NANO_SOURCE_OBJECTS))
$(addprefix $(NANO_POWER_TRIAL),chat lane benchmark executor): $(NANO_POWER_OBJECTS)
NANO_CURVE_TRIAL = $(NANO_POWER_TRIAL)curve-
NANO_CURVE_OBJECTS = $(subst power-scaled.o,curve-scaled.o,$(NANO_POWER_OBJECTS))
$(addprefix $(NANO_CURVE_TRIAL),chat lane benchmark executor): $(NANO_CURVE_OBJECTS)
NANO_ROUND_TRIAL = $(NANO_CURVE_TRIAL)round-
NANO_ROUND_OBJECTS = $(subst curve-scaled.o,round-scaled.o,$(NANO_CURVE_OBJECTS))
$(addprefix $(NANO_ROUND_TRIAL),chat lane benchmark executor): $(NANO_ROUND_OBJECTS)
NANO_STAGE_FP8_TRIAL = $(NANO_ROUND_TRIAL)stage-
NANO_STAGE_FP8_OBJECTS = $(subst round-scaled.o,stage-fp8-scaled.o,$(NANO_ROUND_OBJECTS))
$(addprefix $(NANO_STAGE_FP8_TRIAL),chat lane benchmark executor): $(NANO_STAGE_FP8_OBJECTS)
NANO_STATUS_PICK_TRIAL = $(NANO_STAGE_FP8_TRIAL)status-
NANO_STATUS_PICK_OBJECTS = $(subst checked-argmax.o,status-argmax.o,$(NANO_STAGE_FP8_OBJECTS))
$(addprefix $(NANO_STATUS_PICK_TRIAL),chat lane benchmark executor): $(NANO_STATUS_PICK_OBJECTS)
NANO_CONTEXT_TRIAL = $(NANO_STATUS_PICK_TRIAL)context-
NANO_CONTEXT_OBJECTS = $(subst index-warp-sparse.o,context-head-sparse.o,$(NANO_STATUS_PICK_OBJECTS))
$(addprefix $(NANO_CONTEXT_TRIAL),chat lane benchmark executor): $(NANO_CONTEXT_OBJECTS)
NANO_WAVE_TRIAL = $(NANO_CONTEXT_TRIAL)wave-
NANO_WAVE_OBJECTS = $(subst stage-fp8-scaled.o,quad-fp8-scaled.o,$(NANO_CONTEXT_OBJECTS))
$(addprefix $(NANO_WAVE_TRIAL),chat lane benchmark executor): $(NANO_WAVE_OBJECTS)
NANO_REGISTER_TRIAL = $(NANO_WAVE_TRIAL)reg-
$(addprefix $(NANO_REGISTER_TRIAL),chat lane benchmark executor): $(subst read-residual.o,register-residual.o,$(NANO_WAVE_OBJECTS))
NANO_SPANLONG_TRIAL = $(NANO_REGISTER_TRIAL)sl-
NANO_SPANLONG_OBJECTS = $(subst read-residual.o,spanlong-residual.o,$(NANO_WAVE_OBJECTS))
$(addprefix $(NANO_SPANLONG_TRIAL),chat lane benchmark executor): $(NANO_SPANLONG_OBJECTS)
NANO_PROLOGUE_TRIAL = $(NANO_SPANLONG_TRIAL)gp-
$(addprefix $(NANO_PROLOGUE_TRIAL),chat lane benchmark executor): $(subst finite-gdp.o,prologue-gdp.o,$(NANO_SPANLONG_OBJECTS))
NANO_FUSE_GDP_TRIAL = $(NANO_PROLOGUE_TRIAL)gf-
$(addprefix $(NANO_FUSE_GDP_TRIAL),chat lane benchmark executor): $(subst finite-gdp.o,fuse-gdp.o,$(NANO_SPANLONG_OBJECTS))
NANO_PARITY_TRIAL = $(NANO_PROLOGUE_TRIAL)gr-
NANO_PARITY_OBJECTS = $(subst quad-fp8-scaled.o,parity-quad-fp8-scaled.o,$(subst context-head-sparse.o,parity-context-head-sparse.o,$(subst finite-gdp.o,prologue-gdp.o,$(NANO_SPANLONG_OBJECTS))))
$(addprefix $(NANO_PARITY_TRIAL),chat lane benchmark executor): $(NANO_PARITY_OBJECTS)
NANO_FIXED_TRIAL = $(NANO_PARITY_TRIAL)fx-
NANO_FIXED_OBJECTS = $(subst parity-context-head-sparse.o,fixed-context-head-sparse.o,$(NANO_PARITY_OBJECTS))
$(addprefix $(NANO_FIXED_TRIAL),tasks-chat chat lane benchmark executor): $(NANO_FIXED_OBJECTS)
NANO_TREE_TRIAL = $(NANO_FIXED_TRIAL)b1-
$(addprefix $(NANO_TREE_TRIAL),tasks-chat chat lane benchmark executor): $(subst spanlong-residual.o,b1-residual.o,$(NANO_FIXED_OBJECTS))
NANO_ATTENTION_TRIAL = $(NANO_TREE_TRIAL)b3a-
NANO_ATTENTION_OBJECTS = $(subst fixed-context-head-sparse.o,tree-context-head-sparse.o,$(subst spanlong-residual.o,b1-residual.o,$(NANO_FIXED_OBJECTS)))
$(addprefix $(NANO_ATTENTION_TRIAL),tasks-chat chat lane benchmark executor): $(NANO_ATTENTION_OBJECTS)
NANO_R1_TRIAL = $(NANO_TREE_TRIAL)r1-
NANO_R2_TRIAL = $(NANO_R1_TRIAL)r2-
IFN_ROUTE_FLAGS = $(if $(filter r1-experts.o r2-experts.o,$(@F)),-DIFN_WEIGHTED_RMS_CONTROL -DIFN_TREE_RMS_CONTROL) $(if $(filter r2-experts.o,$(@F)),-DIFN_ROUTE_MERGE_CONTROL)
$(BUILD_DIR)/r1-experts.o $(BUILD_DIR)/r2-experts.o: cuda/weighted_rms.cuh cuda/ordered_residual.cuh cuda/route_merge.cuh
NANO_R1_OBJECTS = $(subst four-experts.o,r1-experts.o,$(subst spanlong-residual.o,b1-residual.o,$(NANO_FIXED_OBJECTS)))
$(addprefix $(NANO_R1_TRIAL),tasks-chat chat lane benchmark executor): $(NANO_R1_OBJECTS)
$(addprefix $(NANO_R2_TRIAL),tasks-chat chat lane benchmark executor): $(subst r1-experts.o,r2-experts.o,$(NANO_R1_OBJECTS))
NANO_COMBINED_TRIAL = $(NANO_ATTENTION_TRIAL)r2-
$(addprefix $(NANO_COMBINED_TRIAL),tasks-chat chat lane benchmark executor): $(subst four-experts.o,r2-experts.o,$(NANO_ATTENTION_OBJECTS))
NANO_PACKED_TRIALS = $(NANO_COMBINED_TRIAL) $(NANO_ATTENTION_TRIAL) $(NANO_R2_TRIAL) $(NANO_R1_TRIAL) $(NANO_TREE_TRIAL) $(NANO_FIXED_TRIAL) $(NANO_PARITY_TRIAL) $(NANO_FUSE_GDP_TRIAL) $(NANO_PROLOGUE_TRIAL) $(NANO_SPANLONG_TRIAL) $(NANO_REGISTER_TRIAL) $(NANO_WAVE_TRIAL) $(NANO_CONTEXT_TRIAL) $(NANO_STATUS_PICK_TRIAL) $(NANO_STAGE_FP8_TRIAL) $(NANO_ROUND_TRIAL) $(NANO_CURVE_TRIAL) $(NANO_POWER_TRIAL) $(NANO_SOURCE_TRIAL) $(NANO_SOFTMAX_TRIAL) $(NANO_FINITE_TRIAL) $(NANO_BAND_WRITE_TRIAL) $(NANO_READ_TRIAL) $(NANO_INDEX_WARP_TRIAL) $(NANO_QKV_TRIAL) $(NANO_ALL_WRITE_TRIAL) $(NANO_WRITE_TRIAL) $(NANO_HALF_TRIAL) $(NANO_FORK_TRIAL) $(NANO_DUAL_TRIAL) $(NANO_SHORT_TRIAL) $(NANO_MIX_TRIAL) $(NANO_PROJECT_TRIAL) $(NANO_FUSED_TRIAL) $(NANO_SEED_TRIAL) $(NANO_SHAPE_TRIAL) $(NANO_FOUR_TRIAL) $(NANO_BAND_LOOP_TRIAL) $(NANO_SPAN_TRIAL)
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-chat $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-executor: $(subst joint-experts.o,pair-experts.o,$(subst quad-residual.o,chunk-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/checked-bf16-band.o
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-unroll-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-unroll-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-unroll-executor: $(subst joint-experts.o,unrolled-experts.o,$(subst quad-residual.o,chunk-residual.o,$(NANO_QUAD_OBJECTS))) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/checked-bf16-band.o
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-chat $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-chat $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-executor: $(subst quad-residual.o,chunk-residual.o,$(NANO_QUAD_OBJECTS)) $(BUILD_DIR)/checked-argmax.o $(BUILD_DIR)/checked-bf16-band.o
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-chat $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-executor: $(subst quad-residual.o,chunk-residual.o,$(NANO_QUAD_OBJECTS)) $(BUILD_DIR)/checked-argmax.o
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-executor \
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-executor: $(NANO_QUAD_OBJECTS) $(BUILD_DIR)/checked-argmax.o
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-executor: $(NANO_QUAD_OBJECTS)
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-executor \
$(BUILD_DIR)/nano-grouped-joint-join-executor $(BUILD_DIR)/nano-grouped-joint-join-lane $(BUILD_DIR)/nano-grouped-joint-join-benchmark $(BUILD_DIR)/nano-grouped-joint-dynamic-lane $(BUILD_DIR)/nano-grouped-joint-dynamic-benchmark: $(NANO_DYNAMIC_OBJECTS)
$(BUILD_DIR)/nano-grouped-vector8-lane $(BUILD_DIR)/nano-grouped-vector8-benchmark: $(subst warp-scaled.o,vector-scaled.o,$(NANO_GROUPED_OBJECTS))
# Retain the ordered BF16, MXFP8 and grouped MXFP4 reductions while
# exercising the same staging, conversion and joined projection schedule.
$(BUILD_DIR)/nano-grouped-rms-join-executor $(BUILD_DIR)/nano-grouped-rms-join-chat $(BUILD_DIR)/nano-grouped-rms-join-lane $(BUILD_DIR)/nano-grouped-rms-join-benchmark: \
    $(BUILD_DIR)/ordered-tile-gdp.o $(BUILD_DIR)/stage-residual.o $(BUILD_DIR)/ordered-dynamic-scaled.o \
    $(BUILD_DIR)/head-sparse.o $(BUILD_DIR)/grouped-experts.o
$(BUILD_DIR)/nano-grouped-rms-lane $(BUILD_DIR)/nano-grouped-rms-benchmark: $(subst checked-residual.o,warp-residual.o,$(subst checked-sparse.o,head-sparse.o,$(NANO_GROUPED_OBJECTS)))
$(BUILD_DIR)/nano-grouped-vector-lane $(BUILD_DIR)/nano-grouped-vector-benchmark: $(subst grouped-experts.o,vector-grouped-experts.o,$(NANO_GROUPED_OBJECTS))
$(BUILD_DIR)/nano-grouped-a8-lane $(BUILD_DIR)/nano-grouped-lane $(BUILD_DIR)/nano-grouped-chat $(BUILD_DIR)/nano-grouped-benchmark: $(NANO_GROUPED_OBJECTS)
$(BUILD_DIR)/nano-grouped-index-lane $(BUILD_DIR)/nano-grouped-index-chat $(BUILD_DIR)/nano-grouped-index-benchmark $(BUILD_DIR)/nano-grouped-index-boundary: $(subst checked-sparse.o,bitonic-sparse.o,$(NANO_GROUPED_OBJECTS))
$(BUILD_DIR)/nano-grouped-head-lane $(BUILD_DIR)/nano-grouped-head-chat $(BUILD_DIR)/nano-grouped-head-benchmark $(BUILD_DIR)/nano-grouped-head-boundary: $(subst checked-sparse.o,head-sparse.o,$(NANO_GROUPED_OBJECTS))
$(BUILD_DIR)/nano-grouped-index-boundary $(BUILD_DIR)/nano-grouped-head-boundary: test/nano_boundary.c src/cpu/nemochonk/round.h src/cpu/nemochonk/sparse.h $(NANO_DEVICE_LANE) $(NANO_SPARSE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_CONSTANTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_VECTOR_FLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_SPARSE) $(NANO_TEXT) $(filter $(NANO_CONSTANTS),$^) $(NANO_VECTOR_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

NANO_RESIDENCY = $(if $(filter nano-resident-%,$(@F)),-DIFN_NANO_RESIDENT_OUTPUT)
$(BUILD_DIR)/nano-subgroup-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_SUBGROUP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_SUBGROUP_FLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_SUBGROUP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-lane $(NANO_CROSS_LANE) $(addsuffix lane,$(NANO_PACKED_TRIALS)) $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-unroll-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-lane $(BUILD_DIR)/nano-grouped-joint-join-indexed-lane $(BUILD_DIR)/nano-grouped-rms-join-lane $(BUILD_DIR)/nano-grouped-joint-join-lane $(BUILD_DIR)/nano-grouped-joint-dynamic-lane $(BUILD_DIR)/nano-grouped-joint-tile-lane $(BUILD_DIR)/nano-grouped-joint-stage-lane $(BUILD_DIR)/nano-grouped-a8-lane $(BUILD_DIR)/nano-grouped-joint-a8-lane $(BUILD_DIR)/nano-grouped-joint-lane $(BUILD_DIR)/nano-grouped-vector8-lane $(BUILD_DIR)/nano-grouped-rms-lane $(BUILD_DIR)/nano-grouped-vector-lane $(BUILD_DIR)/nano-grouped-index-lane $(BUILD_DIR)/nano-grouped-head-lane $(BUILD_DIR)/nano-grouped-lane $(BUILD_DIR)/nano-octet-aligned-lane $(BUILD_DIR)/nano-octet-lane $(BUILD_DIR)/nano-parallel-lane $(BUILD_DIR)/nano-bf16-lane $(BUILD_DIR)/nano-mx8-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_CONSTANTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_VECTOR_FLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(filter $(NANO_CONSTANTS),$^) $(NANO_VECTOR_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-warp-lane $(BUILD_DIR)/nano-bank-lane $(BUILD_DIR)/nano-feed-lane $(BUILD_DIR)/nano-rbank-lane $(BUILD_DIR)/nano-full-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_WARP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_WARP_FLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(filter $(NANO_CONSTANTS),$^) $(NANO_WARP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-device-lane $(BUILD_DIR)/nano-resident-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_FORWARD_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_RESIDENCY) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_FORWARD_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-device-lane-check
nano-device-lane-check: $(BUILD_DIR)/nano-device-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

NANO_DEVICE_EXECUTOR = $(sort $(NANO_TEXT) $(NANO_REQUEST) $(NANO_DEVICE_LANE)) src/infer/nemochonk/device_session.c
NANO_DEVICE_CHAT = $(sort $(NANO_DEVICE_EXECUTOR) $(NANO_CHAT_REQUEST)) src/infer/nemochonk/provider.c src/infer/nemochonk/device_provider.c
$(BUILD_DIR)/nano-subgroup-chat: test/nano_chat.c test/nano_prefix.h $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_SUBGROUP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_SUBGROUP_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY -DIFN_NANO_DEVICE_CHAT $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(NANO_SUBGROUP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-chat $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-chat $(NANO_ALL_WRITE_TRIAL)tasks-chat $(NANO_FIXED_TRIAL)tasks-chat $(NANO_TREE_TRIAL)tasks-chat $(NANO_COMBINED_TRIAL)tasks-chat $(NANO_ATTENTION_TRIAL)tasks-chat $(NANO_R1_TRIAL)tasks-chat $(NANO_R2_TRIAL)tasks-chat $(addsuffix chat,$(NANO_PACKED_TRIALS)) $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-chat $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-chat $(BUILD_DIR)/nano-grouped-rms-join-chat $(BUILD_DIR)/nano-grouped-index-chat $(BUILD_DIR)/nano-grouped-head-chat $(BUILD_DIR)/nano-grouped-chat $(BUILD_DIR)/nano-octet-aligned-chat $(BUILD_DIR)/nano-octet-chat $(BUILD_DIR)/nano-parallel-chat $(BUILD_DIR)/nano-bf16-chat $(BUILD_DIR)/nano-mx8-chat: test/nano_chat.c test/nano_prefix.h $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_CONSTANTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_VECTOR_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY -DIFN_NANO_DEVICE_CHAT $(if $(filter %-tasks-chat,$@),-DIFN_TEST_TASK_BATCH) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(filter $(NANO_CONSTANTS),$^) $(NANO_VECTOR_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-warp-chat $(BUILD_DIR)/nano-bank-chat $(BUILD_DIR)/nano-feed-chat $(BUILD_DIR)/nano-rbank-chat $(BUILD_DIR)/nano-full-tasks-chat $(BUILD_DIR)/nano-full-chat: test/nano_chat.c test/nano_prefix.h $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_WARP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_WARP_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY -DIFN_NANO_DEVICE_CHAT $(if $(filter %-tasks-chat,$@),-DIFN_TEST_TASK_BATCH) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(filter $(NANO_CONSTANTS),$^) $(NANO_WARP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-device-chat $(BUILD_DIR)/nano-resident-chat: test/nano_chat.c test/nano_prefix.h $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_FORWARD_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_RESIDENCY) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY -DIFN_NANO_DEVICE_CHAT $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(NANO_FORWARD_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-subgroup-benchmark: test/nano_benchmark.c $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_SUBGROUP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_SUBGROUP_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(NANO_SUBGROUP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-benchmark $(addsuffix benchmark,$(NANO_PACKED_TRIALS)) $(NANO_SHORT_TRIAL)counters-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-unroll-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-benchmark $(BUILD_DIR)/nano-grouped-joint-join-indexed-benchmark $(BUILD_DIR)/nano-grouped-rms-join-benchmark $(BUILD_DIR)/nano-grouped-joint-join-benchmark $(BUILD_DIR)/nano-grouped-joint-dynamic-benchmark $(BUILD_DIR)/nano-grouped-joint-tile-benchmark $(BUILD_DIR)/nano-grouped-joint-stage-benchmark $(BUILD_DIR)/nano-grouped-joint-benchmark $(BUILD_DIR)/nano-grouped-vector8-benchmark $(BUILD_DIR)/nano-grouped-rms-benchmark $(BUILD_DIR)/nano-grouped-vector-benchmark $(BUILD_DIR)/nano-grouped-index-benchmark $(BUILD_DIR)/nano-grouped-head-benchmark $(BUILD_DIR)/nano-grouped-benchmark $(BUILD_DIR)/nano-octet-aligned-benchmark $(BUILD_DIR)/nano-octet-benchmark $(BUILD_DIR)/nano-parallel-benchmark $(BUILD_DIR)/nano-bf16-benchmark $(BUILD_DIR)/nano-mx8-benchmark: test/nano_benchmark.c $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_CONSTANTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_VECTOR_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(filter $(NANO_CONSTANTS),$^) $(NANO_VECTOR_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-warp-benchmark $(BUILD_DIR)/nano-bank-benchmark $(BUILD_DIR)/nano-feed-benchmark $(BUILD_DIR)/nano-rbank-benchmark $(BUILD_DIR)/nano-full-benchmark: test/nano_benchmark.c $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_WARP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_WARP_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(filter $(NANO_CONSTANTS),$^) $(NANO_WARP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-benchmark $(BUILD_DIR)/nano-resident-benchmark: test/nano_benchmark.c $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_FORWARD_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_RESIDENCY) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(NANO_FORWARD_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-device-chat-check
nano-device-chat-check: $(BUILD_DIR)/nano-device-chat
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" Hi

$(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-executor $(addsuffix executor,$(NANO_PACKED_TRIALS)) $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-pair-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-unroll-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-split-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-gdp8-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-mx8-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-pick-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-quad-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-sparse-executor $(BUILD_DIR)/nano-grouped-joint-join-indexed-executor $(BUILD_DIR)/nano-grouped-rms-join-executor $(BUILD_DIR)/nano-grouped-joint-join-executor: test/nano_device_executor.c test/nano_request_trial.h test/nano_callback.h test/nano_prefix.h $(NANO_DEVICE_EXECUTOR) src/model/tokenizer.h $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_CONSTANTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) $(NANO_VECTOR_FLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_EXECUTOR) $(NANO_CONSTANTS) $(NANO_VECTOR_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-device-executor: test/nano_device_executor.c test/nano_request_trial.h test/nano_callback.h test/nano_prefix.h $(NANO_DEVICE_EXECUTOR) src/model/tokenizer.h $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_FORWARD_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_EXECUTOR) $(NANO_FORWARD_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-device-executor-check
nano-device-executor-check: $(BUILD_DIR)/nano-device-executor
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

# Independent diagnostic image. The ordinary lane always uses the original objects.
NANO_WIDE_OBJECTS = $(BUILD_DIR)/wide-sparse.o $(BUILD_DIR)/checked-experts.o $(BUILD_DIR)/wide-gdp.o $(BUILD_DIR)/wide-residual.o $(BUILD_DIR)/wide-scaled.o
$(BUILD_DIR)/nano-wide-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_WIDE_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_WIDE_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-wide-lane-check
nano-wide-lane-check: $(BUILD_DIR)/nano-wide-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Change only the two routed expert activation conversions.
$(BUILD_DIR)/nano-a8-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_FORWARD_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_FORWARD_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-a8-lane-check
nano-a8-lane-check: $(BUILD_DIR)/nano-a8-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Keep W1 and clamp in FP32 before the same W2 input conversion.
NANO_A8_F32_OBJECTS = $(NANO_ATTENTION_OBJECTS) $(BUILD_DIR)/f32-experts.o
$(BUILD_DIR)/nano-a8-f32-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_A8_F32_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_A8_F32_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-a8-f32-lane-check
nano-a8-f32-lane-check: $(BUILD_DIR)/nano-a8-f32-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Diagnostic carry is private to the C lane and its checked GDP adapter.
NANO_CARRY_OBJECTS = $(BUILD_DIR)/wide-sparse.o $(BUILD_DIR)/checked-experts.o $(BUILD_DIR)/carry-gdp.o $(BUILD_DIR)/wide-residual.o $(BUILD_DIR)/wide-scaled.o
$(BUILD_DIR)/nano-carry-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_CARRY_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_GDP_CARRY_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_CARRY_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-sum-intervention: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_CARRY_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_GDP_CARRY_CONTROL -DIFN_TEST_SUM_INTERVENTION -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_CARRY_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
# Hold all carry operators fixed except normalization of already selected scores.
NANO_WEIGHT_OBJECTS = $(subst checked-experts.o,weight-experts.o,$(NANO_CARRY_OBJECTS))
# Private request controls using the same arithmetic and state layout as nano-weight-lane.
$(BUILD_DIR)/nano-weight-chat: test/nano_chat.c test/nano_prefix.h $(NANO_DEVICE_CHAT) $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_WEIGHT_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(BUILD_DIR)/tekken_classes.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_GDP_CARRY_CONTROL -DIFN_ROUTE_WEIGHT_CONTROL -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY -DIFN_NANO_DEVICE_CHAT $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_CHAT) $(NANO_WEIGHT_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
$(BUILD_DIR)/nano-weight-executor: test/nano_device_executor.c test/nano_request_trial.h test/nano_callback.h test/nano_prefix.h $(NANO_DEVICE_EXECUTOR) src/model/tokenizer.h $(wildcard src/infer/nemochonk/*.h) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(IFN_HEADER_DEPS) $(NANO_WEIGHT_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_GDP_CARRY_CONTROL -DIFN_ROUTE_WEIGHT_CONTROL -I$(BUILD_DIR) -DIFN_INFER_COMMON_ONLY $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_EXECUTOR) $(NANO_WEIGHT_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@

$(BUILD_DIR)/nano-weight-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_WEIGHT_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_GDP_CARRY_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_WEIGHT_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-carry-lane-check
nano-carry-lane-check: $(BUILD_DIR)/nano-carry-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Only the residual RMS sum changes in this independent diagnostic.
NANO_TREE_OBJECTS = $(subst checked-residual.o,tree-residual.o,$(NANO_FORWARD_OBJECTS))
$(BUILD_DIR)/nano-tree-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_TREE_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TREE_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-tree-lane-check
nano-tree-lane-check: $(BUILD_DIR)/nano-tree-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Observed packed RMS tile and writer arithmetic, qualification only.
NANO_PACKED_OBJECTS = $(subst checked-residual.o,packed-residual.o,$(NANO_FORWARD_OBJECTS))
$(BUILD_DIR)/nano-packed-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_PACKED_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_PACKED_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-packed-lane-check
nano-packed-lane-check: $(BUILD_DIR)/nano-packed-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Paired with nano-packed-lane, changing only router arithmetic.
$(BUILD_DIR)/nano-tree-route-cuda: $(BUILD_DIR)/nano-route-cuda.o $(BUILD_DIR)/tree-route.o $(BUILD_DIR)/checked-ordered.o $(NANO_ROUTE_CONTROL) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $(NANO_ROUTE_CONTROL) $< $(BUILD_DIR)/tree-route.o $(BUILD_DIR)/checked-ordered.o $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-tree-route-cuda-check
nano-tree-route-cuda-check: $(BUILD_DIR)/nano-tree-route-cuda
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)"

NANO_ROUTE_TREE_OBJECTS = $(subst checked-experts.o,tree-route.o,$(NANO_PACKED_OBJECTS))
$(BUILD_DIR)/nano-packed-route-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_ROUTE_TREE_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_ROUTE_TREE_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-packed-route-lane-check
nano-packed-route-lane-check: $(BUILD_DIR)/nano-packed-route-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Paired with nano-a8-f32-lane, changing only W2 finalization.
NANO_A8_SUM_OBJECTS = $(NANO_ATTENTION_OBJECTS) $(BUILD_DIR)/bf16-sum.o
$(BUILD_DIR)/nano-a8-sum-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_A8_SUM_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_A8_SUM_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-a8-sum-lane-check
nano-a8-sum-lane-check: $(BUILD_DIR)/nano-a8-sum-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Paired with nano-device-lane, changing only the value-product operand.
NANO_BF16_P_OBJECTS = $(subst checked-sparse.o,bf16-p.o,$(NANO_FORWARD_OBJECTS))
$(BUILD_DIR)/nano-bf16-p-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_BF16_P_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_BF16_P_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-bf16-p-lane-check
nano-bf16-p-lane-check: $(BUILD_DIR)/nano-bf16-p-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Paired with nano-device-lane, changing only inverse RMS in the GDP gate.
NANO_RSQRT_OBJECTS = $(subst checked-ordered.o,rsqrt-gdp.o,$(NANO_FORWARD_OBJECTS))
$(BUILD_DIR)/nano-rsqrt-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_RSQRT_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_RSQRT_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-rsqrt-lane-check
nano-rsqrt-lane-check: $(BUILD_DIR)/nano-rsqrt-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Joint precision diagnostic for the independent Mistral operator capture.
# Keep the ordinary lane and all single-variable images separate.
NANO_MATCHED_OBJECTS = $(BUILD_DIR)/rsqrt-gdp.o $(BUILD_DIR)/packed-residual.o $(BUILD_DIR)/checked-scaled.o $(BUILD_DIR)/bf16-p.o $(BUILD_DIR)/matched-experts.o
$(BUILD_DIR)/nano-matched-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_MATCHED_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_MATCHED_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-matched-lane-check
nano-matched-lane-check: $(BUILD_DIR)/nano-matched-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Retain the packed wide read and use the existing pairwise fallback for short rows.
NANO_LATENT_OBJECTS = $(subst packed-residual.o,paired-residual.o,$(NANO_MATCHED_OBJECTS))
$(BUILD_DIR)/nano-latent-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_LATENT_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_LATENT_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-latent-lane-check
nano-latent-lane-check: $(BUILD_DIR)/nano-latent-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Hold the paired residuals fixed. Change only the 128-column key norm sum.
NANO_KEY_OBJECTS = $(subst rsqrt-gdp.o,key-gdp.o,$(NANO_LATENT_OBJECTS))
$(BUILD_DIR)/nano-key-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_KEY_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_KEY_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-key-lane-check
nano-key-lane-check: $(BUILD_DIR)/nano-key-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Paired with nano-matched-lane. Only the two expert activation conversions change.
$(BUILD_DIR)/nano-log2-lane $(BUILD_DIR)/nano-e8m0-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_MATCHED_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL $(if $(filter nano-log2-lane,$(@F)),-DIFN_EXPERT_LOG2_CONTROL,-DIFN_EXPERT_FULL_E8M0_CONTROL) -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_MATCHED_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-e8m0-lane-check nano-log2-lane-check
nano-e8m0-lane-check nano-log2-lane-check: %-check: $(BUILD_DIR)/%
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)

# Paired with nano-log2-lane. Only the GDP 128-wide sum order changes.
NANO_TREE_GDP_OBJECTS = $(subst rsqrt-gdp.o,tree-gdp.o,$(NANO_MATCHED_OBJECTS))
$(BUILD_DIR)/nano-tree-gdp-lane: test/nano_device_lane.c test/nano_trace_input.h $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TEXT_HEADERS) $(NANO_DEVICE_HEADERS) $(NANO_TREE_GDP_OBJECTS) $(BUILD_DIR)/nano_pins.inc $(GPU_STATIC) $(HOST_STATIC)
	$(CC) $(CPPFLAGS) -DIFN_EXPERT_A8_CONTROL -DIFN_EXPERT_LOG2_CONTROL -I$(BUILD_DIR) $(CFLAGS) $(WARNFLAGS) $(IFN_CPU_REFERENCE_FP) $< $(NANO_DEVICE_LANE) $(NANO_TEXT) $(NANO_TREE_GDP_OBJECTS) $(GPU_STATIC) $(HOST_STATIC) $(CUDA_LIBS) $(LDFLAGS) -o $@
.PHONY: nano-tree-gdp-lane-check
nano-tree-gdp-lane-check: $(BUILD_DIR)/nano-tree-gdp-lane
	$(PYTHON) -B tools/run_cuda_smoke.py "$(CUDA_RUNTIME_PATH)" $< "$(NANO_CHECKPOINT)" "$(NANO_PRIVATE_TRACE)" $(if $(filter 1,$(NANO_FIVE)),--five)
