#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only under an exclusive lab reservation. No service control here.
set -euo pipefail
umask 077
ulimit -c 0
: "${GPU0:?}" "${GPU1:?}" "${GPU_LOCK:?}" "${MODEL:?}"
[[ "$GPU0" != "$GPU1" && "$GPU0" == GPU-* && "$GPU1" == GPU-* ]]
bin=$(realpath "$1")
out=$(realpath "$2")
[[ ! -e $out/before && ! -e $out/complete ]]
if [[ $# == 5 && ( $3 == --zero-charts || $3 == --zero-short ||
    $3 == --four-charts || $3 == --four-short || $3 == --four-replica ||
    $3 == --four-stability || $3 == --four-answers || $3 == --four-prompts || $3 == --four-transfer ||
    $3 == --four-photos || $3 == --four-photo-budget ) ]]; then
    variant=zero
    if [[ $3 == --four-* ]]; then variant=four; fi
    driver=http_${variant}.py
    if [[ $3 == --four-replica ]]; then driver=http_replica.py; fi
    if [[ $3 == --four-stability ]]; then driver=http_stability.py; fi
    if [[ $3 == --four-answers ]]; then driver=http_answers.py; fi
    if [[ $3 == --four-prompts ]]; then driver=http_prompts.py; fi
    if [[ $3 == --four-transfer ]]; then driver=http_transfer.py; fi
    if [[ $3 == --four-photos || $3 == --four-photo-budget ]]; then driver=http_photos.py; fi
    server=$(realpath "$4")
    candidate=$(realpath "$5")
    mkdir "$out"
    sha256sum "$server" "$bin"/lib/*.so "$candidate"/lib/*.so logo-small.png >"$out/build.sha256"
    command=(python3 -B test/small_persistent/"$driver" "$server" "$MODEL" "$out"
             "$bin/lib/libinkleberry-small-retention.so" "$candidate/lib/libinkleberry-small-${variant}.so" "$3")
elif [[ $# == 4 && ( $3 == --capture-charts || $3 == --capture-short ) ]]; then
    server=$(realpath "$4")
    mkdir "$out"
    sha256sum "$server" "$bin"/lib/*.so logo-small.png >"$out/build.sha256"
    command=(python3 -B test/small_persistent/http_hot.py "$server" "$MODEL" "$out"
             "$bin/lib/libinkleberry-small-picks.so" "$3")
elif [[ ( $# == 5 || $# == 6 ) && ( $3 == --hot-study || $3 == --holdout ) ]]; then
    driver=http_hot.py
    if [[ $3 == --holdout ]]; then
        driver=http_holdout.py
    fi
    server=$(realpath "$4")
    hot=$(realpath "$5")
    mkdir "$out"
    sha256sum "$server" "$bin"/lib/*.so "$hot"/lib/*.so logo-small.png >"$out/build.sha256"
    command=(python3 -B "test/small_persistent/$driver" "$server" "$MODEL" "$out"
             "$bin/lib/libinkleberry-small-retention.so" "$hot/lib/libinkleberry-small-hot.so")
    if [[ $# == 6 ]]; then
        capped=$(realpath "$6")
        sha256sum "$capped"/lib/*.so >>"$out/build.sha256"
        command+=("$capped/lib/libinkleberry-small-cap.so")
    fi
elif [[ $# == 5 && $3 == --retention ]]; then
    server=$(realpath "$4")
    [[ -f $5/suite.json ]]
    mkdir "$out"
    sha256sum "$server" "$bin"/lib/*.so logo-small.png "$5/suite.json" >"$out/build.sha256"
    command=(python3 -B test/small_persistent/http_retention.py "$server" "$bin/lib/libinkleberry-small-retention.so" "$MODEL" "$out" "$5")
elif [[ $# == 5 && $3 == --transitions ]]; then
    server=$(realpath "$4")
    library=libinkleberry-small.so
    if [[ $5 == --trace ]]; then
        library=libinkleberry-small-trace.so
    else
        [[ -f $5/suite.json ]]
    fi
    mkdir "$out"
    sha256sum "$server" "$bin"/lib/*.so logo-small.png >"$out/build.sha256"
    command=(python3 -B test/small_persistent/http_transitions.py "$server" "$bin/lib/$library" "$MODEL" "$out" "$5")
elif [[ $# == 4 && $3 == --http ]]; then
    server=$(realpath "$4")
    mkdir "$out"
    sha256sum "$server" "$bin"/lib/*.so logo-small.png >"$out/build.sha256"
    command=(python3 -B test/small_persistent/http_vision.py "$server" "$bin/lib/libinkleberry-small.so" "$MODEL" "$out")
elif [[ $# == 5 && $3 == --provider ]]; then
    # Compile solely against the installed headers and the versioned export.
    oracle=$(realpath "$4")
    pixels=$(realpath "$5")
    [[ $(cat "$oracle/exit-status") == 0 && -f $oracle/complete ]]
    mkdir "$out"
    "${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror -I"$bin/include" \
        test/small_persistent/vision_provider.c -L"$bin/lib" -Wl,-rpath,"$bin/lib" \
        -linkleberry-small -o "$out/client"
    sha256sum "$out/client" "$bin"/lib/*.so "$oracle"/*.{input,output} "$pixels/logo.pixels" >"$out/build.sha256"
    command=("$out/client" "$MODEL" "$oracle" "$pixels")
else
    [[ $# == 2 && -f $out/inputs.json ]]
    (cd "$bin" && sha256sum -c SHA256SUMS)
    sha256sum "$bin/vision" "$out/inputs.json" >"$out/build.sha256"
    command=("$bin/vision" "$MODEL" "$out")
fi
exec 9<>"$GPU_LOCK"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6
guard() {
    local gpu
    for gpu in "$GPU0" "$GPU1"; do
        INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py \
            "${CUDA_ROOT:-/usr/local/cuda-13.5}/lib64" /bin/true || return 1
    done
}
snapshot() {
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv || return 1
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv || return 1
}
services() {
    local unit
    for unit in hs-infer-ds41-1017-exl3-sm120-tp2 hs-metrics ollama hs-gateway; do
        echo "$unit"
        systemctl show "$unit.service" -p ActiveState -p SubState || return 1
    done
}
finish() {
    local rc=$?
    set +e
    snapshot >"$out/after" || rc=1
    services >"$out/services.after" || rc=1
    diff -u "$out/services.before" "$out/services.after" || rc=1
    guard || rc=1
    cat "$out/after" "$out/services.after"
    echo "$rc" >"$out/exit-status"
    exit "$rc"
}
services >"$out/services.before"
trap finish EXIT
snapshot >"$out/before"
[[ $(systemctl show hs-gateway.service -p ActiveState --value) == inactive ]]
guard
CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" "${command[@]}" | tee "$out/run.log"
