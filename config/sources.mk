# Canonical source groups shared by modular and generated builds.
HOST = src/platform/host_clock.c src/platform/host_posix.c src/platform/host_win.c src/core/foundation.c src/core/sha256.c src/core/json.c src/model/safetensors.c src/model/tokenizer_load.c src/model/tokenizer.c src/model/inkling.c src/model/vision_input.c src/model/vision_model.c src/model/weights_runtime.c src/model/weights_recipe.c src/engine/sampling.c src/engine/lookup.c src/model/chat.c src/model/stream.c
GPU_HOST = src/engine/engine_vision_provider.c src/engine/vision_features.c src/engine/engine_vision_session.c src/engine/engine_vision_encoder.c src/engine/engine_vision_block.c src/engine/engine_vision_patch.c src/engine/engine_vision_cuda.c src/engine/engine_batch.c src/engine/engine_batch_forward.c src/engine/engine_bind.c src/engine/engine_layout.c src/engine/engine_forward.c src/engine/engine_spec.c src/engine/engine_adaptive.c src/engine/engine_prefix.c src/engine/engine_prefill.c src/engine/engine_runtime.c src/engine/device_cuda.c src/engine/gpu_cuda.c
INFER = src/infer/infer_vision_input.c src/infer/infer_vision.c src/infer/infer.c src/infer/infer_lifecycle.c src/infer/infer_model.c src/infer/infer_session.c src/infer/infer_request.c src/infer/infer_inkling_io.c src/infer/infer_batch.c
# Private CPU reference sources. Independent of GPU_HOST and the base embedding.
CPU_REFERENCE = src/cpu/weight_decode.c src/cpu/weights.c src/cpu/operators.c src/cpu/forward.c src/cpu/attention.c src/cpu/decoder.c src/cpu/decoder_math.c src/cpu/decoder_weights.c src/cpu/simd.c
CPU_REFERENCE_HEADERS = src/cpu/weight_decode.h src/cpu/weights.h src/cpu/operators.h src/cpu/attention.h src/cpu/forward.h src/cpu/decoder.h src/cpu/simd.h
CPU_PROVIDER = src/infer/cpu/provider.c src/infer/cpu/request.c src/infer/cpu/batch.c
CPU_PROVIDER_HEADERS = src/infer/cpu/provider.h
PUBLIC_HEADERS = include/ifn_infer_vision.h include/ifn.h include/ifn_core.h include/ifn_version.h include/ifn_chat.h include/ifn_weights.h include/ifn_gpu.h include/ifn_engine.h include/ifn_infer.h include/ifn_infer_inkling.h include/ifn_infer_batch.h

# Optional POSIX lifecycle adapter, excluded from inference/amalgamation groups.
SERVING = src/serving/core.c
SERVING_HEADERS = include/serving/ifn_serving.h
SERVING_HTTP = src/serving/http/server.c
SERVING_TOOLS = src/serving/tools/inkling.c
SERVING_MEDIA = src/serving/media/image.c
SERVING_TOOLS_HEADERS = include/serving/ifn_tools_images.h include/serving/ifn_tools.h include/serving/ifn_tools_inkling.h
SERVING_HTTP_HEADERS = include/serving/ifn_tools.h include/serving/ifn_http.h include/serving/ifn_transport.h
SERVING_KEEL = src/serving/transports/keel/transport.c
SERVING_KEEL_HEADERS = include/serving/ifn_transport_keel.h

# Private CPU qualification only.
NANO_MODEL = src/model/nemochonk/checkpoint.c
