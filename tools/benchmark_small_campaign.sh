#!/usr/bin/env bash
# Linux operator probe. Run at the checkout root under an exclusive reservation.
set -euo pipefail
: "${MODEL:?}" "${VERIFIED:?}" "${HOST:?}" "${CUDA:?}" "${OUT:?}" "${GPU0:?}" "${GPU1:?}"
case ${1:-fast} in fast|tc-panel|tc-prefix|affinity-reference|affinity|mixed-turnover|pair-turnover|width-turnover|turnover|joint-turnover|capture-turnover|admission|quantum|schedule|schedule-trace|mtp|solo|long|extended|agent|serial|rotation|capture-decode|profile|profile-long|profile-extended) ;; *) exit 2 ;; esac
[[ ${SUITE:-dev} = dev || ${SUITE:-dev} = held ||
   ( ${SUITE:-dev} = corpus && ( ${1:-} = tc-panel || ${1:-} = mtp ||
      ( ${1:-} = extended && ${TC_VERIFY:-0} = 1 ) ||
      ( ( ${1:-} = extended || ${1:-} = profile-extended ) &&
        ${LENGTH:-} = 8192 && ${TC_OUTPUTS:-1} != 1 && -z ${TC_PAIR:-} &&
        ${TC_VERIFY:-0} = 0 && ( ${TC_TURNOVER:-0} = 0 ||
          ( ${TC_TURNOVER:-0} = solo && ${REPEAT:-3} = 7 ) ) ) ) ) ]]
[[ $GPU0 != "$GPU1" ]]
[[ ${MTP_STRIPED:-0} = 0 || ( ${MTP_STRIPED:-0} = 1 && ${1:-} = extended &&
                             ${TC_VERIFY:-0} = 1 && ${MTP_GROUPED:-0} = 1 ) ]]
if [[ ${TC_TURNOVER:-0} = rounds ]]; then
    [[ ${1:-} = extended && -z ${TC_PAIR:-} && ${TC_OUTPUTS:-1} = 1 ]]
fi
# Only reduce the qualified pinned budget. Keep the reservation guard
# unchanged so that both arms of a comparison require the same host.
pins=${EXPERT_PINNED_MIB-61432}
[[ $pins =~ ^(0|[1-9][0-9]{0,4})$ && $pins -le 61432 ]] || exit 2
# Capacity A/B only for the fixed 8K protected pair fixture. Keep the
# normal reserve on every other workload, including longer contexts.
reserve=${PAIR_RESERVE_MIB-8192}
if [[ $reserve != 8192 ]]; then
    [[ $reserve = 4096 && ${1:-} = extended && ${TC_PAIR:-} = protected &&
       ${LENGTH:-} = 8192 && ${TC_OUTPUTS:-} = 128 && ${NO_PEER_ACCESS:-} = 1 ]] || exit 2
fi
[[ $(ulimit -l) = unlimited || $(ulimit -l) -ge 62914560 ]]
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0) = "$GPU0" ]]
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1) = "$GPU1" ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1"
export OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE OMP_NUM_THREADS=4
mkdir "$OUT"
sha256sum "$HOST" "$CUDA" "$MODEL"/{config.json,model.safetensors.index.json} >"$OUT/hashes"
guard() {
    INKLEBERRY_TEST_GPU_UUID=$1 python3 -B tools/run_cuda_smoke.py "${CUDA_LIB:-/usr/local/cuda/lib64}" /bin/true
}
health() {
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
    systemctl list-units --all --no-pager --no-legend 'hs-infer-*' 'hs-metrics*'
}
trap 'if [[ -n ${monitor:-} ]]; then kill "$monitor" 2>/dev/null || true; fi; health' EXIT
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,clocks.sm,power.draw,temperature.gpu \
    --format=csv -lms 500 >"$OUT/gpu.csv" &
monitor=$!
common=(--profile cpu-avx2-fp32-v1 --layer-cut 24 --cuda-gpu 0 --second-gpu 1
        --resident-dense --device-head --reserve-vram-mib "$reserve" --resident-router
        --resident-group --device-route --prompt-last --attention-post
        --prompt-post --resident-constants --retain-dense --prompt-reads --prompt-read-depth 4
        --decode-overlap --reuse-slots --expert-pinned-mib "$pins"
        --expert-ram-mib 360448 --prompt-moe --prompt-overlap
        --expert-vram-mib "${EXPERT_VRAM_MIB:-75776}" --second-vram-mib "${SECOND_VRAM_MIB:-81920}"
        --prompt-reuse 4)
case ${DECODE_PIN:-0} in
    0) ;;
    1)
        [[ ( ${1:-} = mtp || ${1:-} = affinity-reference ) && $pins != 0 ]]
        common+=(--pin-decode)
        ;;
    *) exit 2 ;;
esac
outputs=${TC_OUTPUTS:-1}
case ${PROFILE_WARM:-0} in
    0) ;;
    1) [[ ${1:-} = profile-extended && $outputs != 1 && -z ${TC_PAIR:-} ]] ;;
    *) exit 2 ;;
esac
if [[ $outputs != 1 ]]; then
    [[ ( ${1:-} = extended || ${1:-} = profile-extended ) && $outputs =~ ^[1-9][0-9]{0,4}$ ]]
    common+=(--continue-tc)
fi
case ${DECODE_PEER:-0} in
    0) ;;
    1) common+=(--decode-peer) ;;
    *) exit 2 ;;
esac
case ${DECODE_LOCAL_LRU:-0} in
    0) ;;
    1) [[ $outputs != 1 ]]; common+=(--decode-local-lru) ;;
    ranked|protected|frequency)
        [[ $outputs != 1 && -z ${TC_PAIR:-} ]]
        common+=(--decode-local-lru --tc-rank-prompt)
        if [[ $DECODE_LOCAL_LRU = protected ]]; then common+=(--tc-protect-hits); fi
        if [[ $DECODE_LOCAL_LRU = frequency ]]; then
            [[ -n ${INKLEBERRY_SMALL_DECODE_STAGE:-} ]]
            common+=(--tc-prompt-frequency --tc-match-slots)
        fi
        ;;
    *) exit 2 ;;
esac
scalar_head=--head-on-first
case ${SPLIT_HEAD:-0} in
    0) ;;
    1) [[ ( ${1:-} = extended || ${1:-} = profile-extended ) && ${SOLO_STRIPE:-0} = 1 &&
          ${TC_TURNOVER:-0} = solo && ${TC_OUTPUTS:-1} -gt 1 && ${TC_VERIFY:-0} = 0 && -z ${TC_PAIR:-} ]]
       scalar_head=--split-head ;;
    *) exit 2 ;;
esac
case ${SOLO_STRIPE:-0} in
    0) ;;
    1) [[ ${DECODE_LOCAL_LRU:-} = frequency && ${NO_PEER_ACCESS:-} = 1 && $pins -le 61420 ]]
       common+=(--solo-stripe) ;;
    *) exit 2 ;;
esac
[[ ${MTP_MATCHED:-0} = 0 || ( ${MTP_MATCHED:-0} = 1 && ${TC_VERIFY:-0} = 1 &&
   ${MTP_STRIPED:-0} = 1 && ${MTP_GROUPED:-0} = 1 && -n ${INKLEBERRY_SMALL_DECODE_STAGE:-} ) ]]
[[ ${MTP_FREQUENCY:-0} = 0 || ( ${MTP_FREQUENCY:-0} = 1 && ${MTP_MATCHED:-0} = 1 ) ]]
verify_stage=()
if [[ -n ${INKLEBERRY_SMALL_DECODE_STAGE:-} || -n ${INKLEBERRY_SMALL_STAGE_CPUS:-} ]]; then
    [[ ( ${1:-} = extended || ${1:-} = profile-extended ) && $pins -le 61426 && -f ${INKLEBERRY_SMALL_DECODE_STAGE:-} ]]
    [[ ${INKLEBERRY_SMALL_STAGE_CPUS:-} =~ ^[0-9]+(,[0-9]+){6}(,[0-9]+(,[0-9]+){6})?$ ]]
    IFS=, read -ra stage_cpus <<<"$INKLEBERRY_SMALL_STAGE_CPUS"
    if [[ ${TC_VERIFY:-0} = 1 ]]; then
        [[ ${MTP_STRIPED:-0} = 1 && $pins = 0 && ${#stage_cpus[@]} = 14 ]]
        verify_stage=(--decode-stage "$INKLEBERRY_SMALL_DECODE_STAGE" --stage-cpus "${stage_cpus[@]}")
    else
        common+=(--decode-stage "$INKLEBERRY_SMALL_DECODE_STAGE" --stage-cpus "${stage_cpus[@]}")
    fi
fi
if [[ ${PAIR_MATCH_SLOTS:-0} != 0 ]]; then
    [[ $PAIR_MATCH_SLOTS = 1 && (
        ( ${TC_PAIR:-} = protected && ( $1 = extended || $1 = profile-extended ) ) ||
        ( ${TC_PAIR:-} = frequency && $1 = extended ) ) ]]
    common+=(--tc-match-slots)
fi
case ${NO_PEER_ACCESS:-0} in
    0) ;;
    1) common+=(--no-peer-access) ;;
    *) exit 2 ;;
esac
if [[ ${MAPPED_PAGES:-0} = 1 ]]; then
    common+=(--mapped-pages)
else
    common+=(--lazy-pages)
fi
# Mixed execution does not support the scalar post callback. Match both controls.
case ${1:-fast} in
    schedule|schedule-trace|quantum|pair-turnover|mixed-turnover) ;;
    capture-decode|capture-turnover) umask 077; export INKLEBERRY_SMALL_CAPTURE_DECODE=1 ;;
    *) common+=(--decode-post) ;;
esac
proof=(--logit-digest)
if [[ -n ${PROMPT_EP:-} ]]; then
    [[ ${1:-} = extended || ${1:-} = profile-extended || ${1:-} = tc-panel || ${1:-} = tc-prefix ]]
    proof+=(--prompt-ep "$PROMPT_EP")
fi
if [[ ${PROMPT_SCAN:-0} = 1 ]]; then
    [[ -n ${PROMPT_EP:-} ]]
    proof+=(--prompt-scan)
fi
if [[ -n ${SCAN_KEEP_ROWS:-} ]]; then
    [[ $SCAN_KEEP_ROWS =~ ^[1-9][0-9]*$ ]]
    proof+=(--scan-keep-rows "$SCAN_KEEP_ROWS")
fi
if [[ -n ${SCAN_RANK_TAIL:-} ]]; then
    [[ ${SOLO_STRIPE:-0} = 1 && $SCAN_RANK_TAIL =~ ^[1-9][0-9]*$ ]]
    proof+=(--scan-rank-tail "$SCAN_RANK_TAIL")
fi
if [[ ${SCAN_RECYCLE:-0} = 1 ]]; then
    proof+=(--scan-recycle)
fi
case ${SCAN_FORMAT_BANDS:-0} in
    0) ;;
    1) proof+=(--scan-format-bands) ;;
    *) exit 2 ;;
esac
if [[ ${SCAN_STAGE:-0} = 1 ]]; then
    proof+=(--scan-stage)
fi
if [[ -n ${SCAN_MX_PERCENT:-} ]]; then
    [[ ${PROMPT_SCAN:-0} = 1 && $SCAN_MX_PERCENT =~ ^[1-9][0-9]?$ ]]
    proof+=(--scan-mx-percent "$SCAN_MX_PERCENT")
fi
if [[ ${PROMPT_PREFETCH:-0} = 1 ]]; then
    proof+=(--prompt-prefetch)
fi
if [[ ${PREFETCH_YIELD:-0} = 1 ]]; then
    [[ ${PROMPT_PREFETCH:-0} = 1 ]]
    proof+=(--prefetch-yield)
fi
if [[ ${PREFETCH_FIRST_WINDOW:-0} = 1 ]]; then
    [[ ${PREFETCH_YIELD:-0} = 1 && ${PREFETCH_NEXT_MX:-0} = 0 ]]
    proof+=(--prefetch-first-window)
fi
if [[ ${PREFETCH_NEXT_MX:-0} = 1 ]]; then
    [[ ${PREFETCH_YIELD:-0} = 1 ]]
    proof+=(--prefetch-next-mx)
fi
if [[ -n ${PROMPT_PIN_AFTER_MIB:-} ]]; then
    [[ ${PROMPT_SCAN:-0} = 1 && $PROMPT_PIN_AFTER_MIB =~ ^[1-9][0-9]*$ ]]
    proof+=(--pin-after-mib "$PROMPT_PIN_AFTER_MIB")
fi
if [[ ${PROMPT_PIN_MX:-0} = 1 ]]; then
    [[ ${PROMPT_SCAN:-0} = 1 && ${MX_TC:-0} = 1 && -n ${PROMPT_PIN_AFTER_MIB:-} ]]
    proof+=(--pin-layers {40..47})
fi
if [[ ${EP_SUM:-0} = 1 ]]; then
    proof+=(--ep-sum)
fi
if [[ ${WIDE_LT:-0} = 1 ]]; then
    proof+=(--wide-lt)
fi
if [[ ${FIXED_GEMM:-0} = 1 ]]; then
    proof+=(--fixed-gemm)
fi
if [[ ${FLASH:-0} = 1 ]]; then
    proof+=(--flash)
fi
if [[ ${MX_TC:-0} = 1 ]]; then
    proof+=(--mx-tc)
fi
if [[ -n ${DENSE_PARTS:-} ]]; then
    [[ ${DENSE_TC:-0} = 1 ]]
    proof+=(--dense-parts "$DENSE_PARTS")
fi
if [[ ${DENSE_TC:-0} = 1 ]]; then
    proof+=(--dense-tc)
fi
if [[ -n ${MAYA_TC:-} ]]; then
    [[ ${1:-} = extended || ${1:-} = profile-extended || ${1:-} = tc-panel || ${1:-} = tc-prefix ]]
    proof+=(--maya-tc "$MAYA_TC")
fi
run() {
    local name=$1
    shift
    awk '/MemAvailable:/ {exit !($2 >= 452984832)}' /proc/meminfo
    guard "$GPU0"
    guard "$GPU1"
    date -Is
    local cmd=(taskset -c 16-23 python3 -B test/inkling2_small_text.py "$MODEL" "$VERIFIED" "$HOST"
               "$OUT/$name" --cuda-projections "$CUDA" --cuda-attention "$CUDA" "${common[@]}" "${proof[@]}" "$@")
    if [[ ${profile:-0} = 1 ]]; then
        export IFN_SMALL_NVTX=1
        local capture=()
        if [[ $outputs != 1 ]]; then
            export NSYS_NVTX_PROFILER_REGISTER_ONLY=0
            local target=ifn_decode
            if [[ ${PROFILE_WARM:-0} = 1 ]]; then target=ifn_warm_decode; fi
            capture=(--capture-range=nvtx --nvtx-capture="$target" --capture-range-end=stop)
        fi
        cmd=(nsys profile "${capture[@]}" --sample=none --cpuctxsw=none --trace=cuda,nvtx
             --output="$OUT/$name" "${cmd[@]}")
    fi
    printf '%q ' "${cmd[@]}" >"$OUT/$name.cmd"
    echo "RUN $name"
    /usr/bin/time -v -o "$OUT/$name.time" "${cmd[@]}"
    if [[ ${profile:-0} = 1 ]]; then
        nsys export --type sqlite --output "$OUT/$name.sqlite" "$OUT/$name.nsys-rep"
    fi
    date -Is
}
admission() {
    local reference=$1 arm
    local -a policy
    shift
    for arm in before reset after; do
        policy=()
        if [[ $arm = reset ]]; then policy=(--frequency-rows 64 --frequency-mru --frequency-reset); fi
        run "$arm" "$@" --pipeline overlap --pipeline-requests 4 --repeat 7 "${policy[@]}"
        python3 -B test/inkling2_small_pipeline.py "$reference" "$OUT/$arm/pipeline.json"
    done
}
read_turnover() {
    local flag count
    panel=(--generate 128 --prefill-width 128 --prompt-turnover)
    flag=--prompt-ids
    count=0
    while read -ra ids; do
        [[ ${#ids[@]} = 128 ]]
        panel+=("$flag" "${ids[@]}")
        count=$((count+1))
        if [[ $count = 1 ]]; then flag=--alternate-prompt-ids; else flag=--extra-prompt-ids; fi
    done <"$1"
    [[ $count = "${2:-28}" ]]
}
if [[ ${1:-} = mixed-turnover ]]; then
    : "${REFERENCE:?}"
    read_turnover turnover/panel 24
    for arm in before bounded after; do
        workers=4
        if [[ $arm = bounded ]]; then workers=2; fi
        run "$arm" "${panel[@]}" --pipeline mixed --pipeline-requests 4 --repeat 6 --mixed-workers "$workers"
        python3 -B test/inkling2_small_pipeline.py "$REFERENCE" "$OUT/$arm/pipeline.json"
    done
    exit 0
fi
if [[ ${1:-} = pair-turnover ]]; then
    : "${REFERENCE:?}"
    read_turnover turnover/panel 24
    run pairs "${panel[@]}" --pipeline overlap --pipeline-requests 4 --repeat 6 --compare-decode --joint-decode
    python3 -B test/inkling2_small_pipeline.py --check-pair-windows "$REFERENCE" "$OUT/pairs/"{before,pipeline,after}.json
    exit 0
fi
if [[ ${1:-} = width-turnover ]]; then
    : "${REFERENCE:?}"
    [[ ${LANES:?} = 2 || $LANES = 4 || $LANES = 8 ]]
    read_turnover turnover/panel 24
    run lanes "${panel[@]}" --pipeline overlap --pipeline-requests "$LANES" --repeat "$((24 / LANES))"
    python3 -B test/inkling2_small_pipeline.py "$REFERENCE" "$OUT/lanes/pipeline.json"
    exit 0
fi
if [[ ${1:-} = affinity-reference ]]; then
    read_turnover turnover/panel
    case ${SOLO_ADMISSION:-lru} in
        lru) ;;
        reset) panel+=(--frequency-rows 64 --frequency-mru --frequency-reset) ;;
        *) exit 2 ;;
    esac
    run reference "${panel[@]}" --repeat 28
    exit 0
fi
if [[ ${1:-} = affinity ]]; then
    : "${REFERENCE:?}"
    python3 -B tools/benchmark_small_affinity.py turnover/panel "$REFERENCE" "$OUT/grouped" >"$OUT/order.json"
    for arm in before grouped-trial after; do
        source=turnover/panel
        reference=$REFERENCE
        if [[ $arm = grouped-trial ]]; then
            source=$OUT/grouped/panel
            reference=$OUT/grouped/reference.json
        fi
        read_turnover "$source"
        run "$arm" "${panel[@]}" --pipeline overlap --pipeline-requests 4 --repeat 7 \
            --frequency-rows 64 --frequency-mru --frequency-reset
        python3 -B test/inkling2_small_pipeline.py "$reference" "$OUT/$arm/pipeline.json"
    done
    exit 0
fi
if [[ ${1:-} = joint-turnover || ${1:-} = turnover || ${1:-} = capture-turnover ]]; then
    read_turnover turnover/panel
    if [[ $1 = joint-turnover ]]; then
        : "${REFERENCE:?}"
        panel+=(--pipeline overlap --pipeline-requests 4 --repeat 7
                --frequency-rows 64 --frequency-mru --frequency-reset)
        for arm in joint after; do
            extra=()
            if [[ $arm = joint ]]; then extra=(--joint-prompt "${JOINT_WIDTH:-4}"); fi
            run "$arm" "${panel[@]}" "${extra[@]}"
            python3 -B test/inkling2_small_pipeline.py "$REFERENCE" "$OUT/$arm/pipeline.json"
        done
        exit 0
    fi
    run reference "${panel[@]}" --repeat 28
    if [[ $1 = capture-turnover ]]; then exit 0; fi
    admission "$OUT/reference/generation.json" "${panel[@]}"
    exit 0
fi
if [[ ${SUITE:-dev} = corpus ]]; then
    read -ra a <corpus/c
    read -ra b <corpus/docs
    read -ra c <corpus/python
    read -ra d <corpus/cuda
elif [[ ${SUITE:-dev} = held ]]; then
    read -ra a <held/hungarian
    read -ra b <held/math
    read -ra c <held/extraction
    read -ra d <held/legal
else
    read -ra a <dev/c
    read -ra b <dev/english
    read -ra c <dev/typescript
    read -ra d <dev/json
fi
profile=0
if [[ ${1:-} = profile* ]]; then profile=1; fi
if [[ ${1:-} = tc-prefix ]]; then
    # Change the final 29 tokens in the same attention tile and expert window.
    export INKLEBERRY_SMALL_TRACE_PROMPT=1 OMP_NUM_THREADS=8
    [[ ${#a[@]} -ge 2048 && ${#b[@]} -ge 29 ]]
    run prefix --generate 1 --head-on-first --long-prefill --prefill-width 2048 --repeat 4 \
        --prompt-ids "${a[@]:0:2048}" --alternate-prompt-ids "${a[@]:0:2019}" "${b[@]:0:29}"
    exit 0
fi
if [[ ${1:-} = tc-panel ]]; then
    # Keep route capture for qualification. Time the same panel without
    # serializing expert IDs only after checking against a captured run.
    [[ ${PANEL_TRACE:-1} = 0 || ${PANEL_TRACE:-1} = 1 ]]
    export INKLEBERRY_SMALL_TRACE_PROMPT=${PANEL_TRACE:-1} OMP_NUM_THREADS=8
    n=${PANEL_LENGTH:-512}
    [[ $n = 512 || $n = 16384 ]]
    for length in "${#a[@]}" "${#b[@]}" "${#c[@]}" "${#d[@]}"; do [[ $length -ge $n ]]; done
    run panel --generate 1 --head-on-first --long-prefill --prefill-width "$n" --repeat 8 \
        --prompt-ids "${a[@]:0:n}" --alternate-prompt-ids "${b[@]:0:n}" \
        --extra-prompt-ids "${c[@]:0:n}" --extra-prompt-ids "${d[@]:0:n}"
    exit 0
fi
if [[ ${1:-} = extended && ${TC_VERIFY:-0} = 1 ]]; then
    n=${LENGTH:?}
    case "$n" in 128) width=128 ;; 896) width=1024 ;; 1920) width=2048 ;; *) exit 2 ;; esac
    [[ $outputs = 128 && ${MAYA_TC:?} = native-nvfp4x4-f32-v1 &&
       ${DECODE_LOCAL_LRU:-0} = 1 && ${NO_PEER_ACCESS:-0} = 1 && ${#a[@]} -ge $n && ${#b[@]} -ge $n ]]
    [[ ${MTP_GROUPED:-0} =~ ^[01]$ && ${PROMPT_PREFETCH:-0} = 0 && -z ${SCAN_KEEP_ROWS:-} ]]
    sha256sum "${DRAFT:?}" >>"$OUT/hashes"
    panel=(--generate 128 --long-prefill --prefill-width "$width" --repeat 14
           --prompt-ids "${a[@]:0:n}" --alternate-prompt-ids "${b[@]:0:n}")
    greedy_proof=("${proof[@]}")
    run greedy "${panel[@]}"
    [[ ${proof[0]} = --logit-digest ]]
    proof=("${proof[@]:1}")
    proof+=(--verify-mtp "$DRAFT" --target-width 2 --draft-prefix --draft-reuse
            --draft-token-only --mtp-reference "$OUT/greedy/generation.json")
    run mtp_token "${panel[@]}"
    python3 -B tools/benchmark_small_campaign.py compare-mtp \
        "$OUT/greedy/generation.json" "$OUT/mtp_token/verification.json" >"$OUT/mtp_token.json"
    if [[ ${MTP_GROUPED:-0} = 1 ]]; then
        run mtp_grouped "${panel[@]}" --verify-grouped
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy/generation.json" "$OUT/mtp_grouped/verification.json" \
            --separate "$OUT/mtp_token/verification.json" >"$OUT/mtp_grouped.json"
    fi
    if [[ ${MTP_STRIPED:-0} = 1 ]]; then
        scalar_policy=()
        target_policy=()
        if [[ ${MTP_FREQUENCY:-0} = 1 ]]; then
            scalar_policy=(--tc-rank-prompt --tc-prompt-frequency --tc-match-slots)
            target_policy=(--verify-frequency)
        fi
        if [[ ${MTP_MATCHED:-0} = 1 ]]; then
            # The independent layer-owner reference stays unchanged.
            matched_scalar() (
                proof=("${greedy_proof[@]}")
                run "$1" "${panel[@]}" --solo-stripe --scan-keep-rows 4 "${verify_stage[@]}" "${scalar_policy[@]}"
            )
            matched_scalar scalar_before
        fi
        run mtp_striped "${panel[@]}" --verify-grouped --verify-striped "${verify_stage[@]}" "${target_policy[@]}"
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy/generation.json" "$OUT/mtp_striped/verification.json" \
            --separate "$OUT/mtp_token/verification.json" >"$OUT/mtp_striped.json"
        if [[ ${MTP_MATCHED:-0} = 1 ]]; then
            matched_scalar scalar_after
            python3 -B tools/benchmark_small_campaign.py compare-mtp \
                "$OUT/greedy/generation.json" "$OUT/mtp_striped/verification.json" \
                --separate "$OUT/mtp_token/verification.json" \
                --matched "$OUT"/{scalar_before,scalar_after}/generation.json >"$OUT/matched.json"
        fi
    fi
    exit 0
fi
if [[ ${1:-} = mtp ]]; then
    # Alternate two independent prompts, one first encounter and six repeats each.
    [[ ${MTP_DRAFT_REUSE:-0} = 0 || ${MTP_DRAFT_REUSE:-0} = 1 ]]
    [[ ${MTP_TOKEN_ONLY:-0} = 0 || ( ${MTP_TOKEN_ONLY:-0} = 1 && ${MTP_DRAFT_REUSE:-0} = 1 ) ]]
    [[ ${MTP_GROUPED:-0} = 0 || ( ${MTP_GROUPED:-0} = 1 && ${MTP_TOKEN_ONLY:-0} = 1 ) ]]
    : "${DRAFT:?}" "${CONTROL:?}"
    sha256sum "$DRAFT" "$CONTROL" >>"$OUT/hashes"
    n=${MTP_LENGTH:-64}
    [[ $n = 64 || $n = 128 ]]
    [[ ${#a[@]} -ge $n && ${#b[@]} -ge $n ]]
    panel=(--generate "$n" --prefill-width "$n" --repeat 14
           --prompt-ids "${a[@]:0:n}" --alternate-prompt-ids "${b[@]:0:n}")
    CUDA=$CONTROL run greedy "${panel[@]}"
    proof=(--verify-mtp "$DRAFT" --target-width 2 --draft-prefix
           --mtp-reference "$OUT/greedy/generation.json")
    run mtp "${panel[@]}"
    if [[ ${MTP_DRAFT_REUSE:-0} = 1 ]]; then
        run mtp_cached "${panel[@]}" --draft-reuse
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy/generation.json" "$OUT/mtp_cached/verification.json" \
            --uncached "$OUT/mtp/verification.json" >"$OUT/mtp_cached.json"
    fi
    python3 -B tools/benchmark_small_campaign.py compare-mtp \
        "$OUT/greedy/generation.json" "$OUT/mtp/verification.json" >"$OUT/mtp.json"
    if [[ ${MTP_TOKEN_ONLY:-0} = 1 ]]; then
        run mtp_token "${panel[@]}" --draft-reuse --draft-token-only
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy/generation.json" "$OUT/mtp_token/verification.json" \
            --captured "$OUT/mtp_cached/verification.json" >"$OUT/mtp_token.json"
    fi
    if [[ ${MTP_GROUPED:-0} = 1 ]]; then
        run mtp_grouped "${panel[@]}" --draft-reuse --draft-token-only --verify-grouped
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy/generation.json" "$OUT/mtp_grouped/verification.json" \
            --separate "$OUT/mtp_token/verification.json" >"$OUT/mtp_grouped.json"
    fi
    # Repeat greedy with the exact target library used for verification.
    proof=(--logit-digest)
    run greedy_after "${panel[@]}"
    python3 -B tools/benchmark_small_campaign.py compare-mtp \
        "$OUT/greedy_after/generation.json" "$OUT/mtp/verification.json" >"$OUT/mtp_after.json"
    if [[ ${MTP_TOKEN_ONLY:-0} = 1 ]]; then
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy_after/generation.json" "$OUT/mtp_token/verification.json" \
            --captured "$OUT/mtp_cached/verification.json" >"$OUT/mtp_token_after.json"
    fi
    if [[ ${MTP_GROUPED:-0} = 1 ]]; then
        python3 -B tools/benchmark_small_campaign.py compare-mtp \
            "$OUT/greedy_after/generation.json" "$OUT/mtp_grouped/verification.json" \
            --separate "$OUT/mtp_token/verification.json" >"$OUT/mtp_grouped_after.json"
    fi
    exit 0
fi
if [[ ${1:-} = profile-long ]]; then
    export OMP_NUM_THREADS=8
    for n in 2048 8192; do
        run "long$n" --generate 1 --head-on-first --long-prefill --prefill-width "$n" \
            --repeat 2 --prompt-ids "${a[@]:0:n}"
    done
    exit 0
fi
if [[ ${1:-} = extended || ${1:-} = profile-extended ]]; then
    export OMP_NUM_THREADS=8
    n=${LENGTH:?}
    case $n in
        2048|8192|16384|21800|32768) width=$n ;;
        # Exercise the first short temporal window and a two-row prefill tail.
        2050) [[ -z ${TC_PAIR:-} && ${TC_TURNOVER:-0} = solo ]]; width=4096 ;;
        # One full 8K scan followed by a seven-row tail in the same forward.
        8199) [[ -z ${TC_PAIR:-} ]]; width=16384 ;;
        *) exit 2 ;;
    esac
    [[ ${#a[@]} -ge $n ]]
    [[ ${REPEAT:-3} = 3 || ${REPEAT:-3} = 7 ]]
    repeats=${REPEAT:-3}
    if [[ $profile = 1 && ${TC_TURNOVER:-0} = solo ]]; then
        [[ -z ${TC_PAIR:-} ]]
        if [[ $outputs != 1 ]]; then
            [[ $repeats = 7 && ${SOLO_STRIPE:-0} = 1 && ${PROFILE_WARM:-0} = 1 &&
               ( ( $n = 21800 && ${SUITE:-dev} = dev ) || ( $n = 8192 && ( ${SUITE:-dev} = corpus || ${SUITE:-dev} = held ) ) ) ]]
            repeats=2
        fi
    elif [[ $profile = 1 && ${TC_PAIR:-} = protected && ${TC_TURNOVER:-0} = corpus ]]; then
        # Capture the second decode, keeping the complete serial-oracle panel.
        [[ $repeats = 3 ]]
    elif [[ $profile = 1 ]]; then
        repeats=2
        if [[ $outputs != 1 && -z ${TC_PAIR:-} && ${PROFILE_WARM:-0} = 0 ]]; then repeats=1; fi
    fi
    (( n + outputs <= 32769 ))
    if [[ -n ${TC_PAIR:-} ]]; then
        [[ $outputs -gt 1 && ${#b[@]} -ge $n && ${NO_PEER_ACCESS:-} = 1 ]]
        [[ $profile = 0 || $TC_PAIR = joint || $TC_PAIR = stripe || $TC_PAIR = parallel || $TC_PAIR = protected ]]
        options=()
        case ${TC_TURNOVER:-0} in
            0) ;;
            1|corpus|transitions)
                [[ ${SUITE:-dev} = dev && $n -le 8192 ]]
                options+=(--prompt-turnover)
                files=(held/hungarian held/math held/legal held/extraction)
                if [[ $TC_TURNOVER = corpus ]]; then files=(corpus/c corpus/docs corpus/python corpus/cuda); fi
                if [[ $TC_TURNOVER = transitions ]]; then
                    [[ $repeats = 7 && $n = 8192 ]]
                    # Change both topic and lane. Revisit sources with disjoint token ranges.
                    files=(held/hungarian corpus/c corpus/docs held/math
                           held/legal corpus/cuda corpus/python held/extraction
                           corpus/c held/hungarian held/math corpus/docs)
                else
                    [[ $repeats = 3 ]]
                fi
                i=0
                for file in "${files[@]}"; do
                    read -ra next_ids <"$file"
                    if (( i >= 8 )); then next_ids=("${next_ids[@]:n:n}"); fi
                    (( ++i ))
                    [[ ${#next_ids[@]} -ge $n ]]
                    options+=(--extra-prompt-ids "${next_ids[@]:0:n}")
                done
                ;;
            *) exit 2 ;;
        esac
        case $TC_PAIR in
            serial) repeats=$((2 * repeats)) ;;
            frequency) options+=(--tc-interleave stripe --tc-parallel-refill --tc-rank-prompt --tc-prompt-frequency) ;;
            protected) options+=(--tc-interleave stripe --tc-parallel-refill --tc-rank-prompt --tc-protect-hits) ;;
            ranked) options+=(--tc-interleave stripe --tc-parallel-refill --tc-rank-prompt) ;;
            parallel) options+=(--tc-interleave stripe --tc-parallel-refill) ;;
            scalar|dense|joint|stripe) options+=(--tc-interleave "$TC_PAIR") ;;
            *) exit 2 ;;
        esac
        run "pair$n" --generate "$outputs" --head-on-first --long-prefill --prefill-width "$n" \
            --repeat "$repeats" "${options[@]}" --prompt-ids "${a[@]:0:n}" --alternate-prompt-ids "${b[@]:0:n-1}"
        exit 0
    fi
    options=()
    if [[ ${TC_TURNOVER:-0} = solo && $profile = 1 && $outputs != 1 ]]; then
        # Trace the first fresh decode after startup. Preserve the full control's input order.
        if [[ ${SUITE:-dev} = held ]]; then read -ra b <held/agent; fi
        [[ $repeats = 2 && ${#b[@]} -ge $n ]]
        options+=(--prompt-turnover --alternate-prompt-ids "${b[@]:0:n}")
    elif [[ ${SUITE:-dev} = held && ${TC_TURNOVER:-0} = solo ]]; then
        # Keep the scored passages outside the 21,800-token development prefixes.
        [[ $n = 8192 && $repeats = 7 && $outputs -gt 1 && ${TC_VERIFY:-0} = 0 ]]
        read -ra agent <held/agent
        [[ ${#a[@]} -ge 2*n && ${#agent[@]} -ge 2*n ]]
        options+=(--prompt-turnover --alternate-prompt-ids "${agent[@]:0:n}")
        for file in held/math held/extraction held/legal held/hungarian held/agent; do
            read -ra next_ids <"$file"
            [[ ${#next_ids[@]} -ge 21800+n ]]
            options+=(--extra-prompt-ids "${next_ids[@]: -n}")
        done
    elif [[ ${SUITE:-dev} = corpus && ${TC_TURNOVER:-0} = solo ]]; then
        # Rotate families in one process. Never replay the startup C passage.
        [[ $n = 8192 && $repeats = 7 && $outputs -gt 1 && ${TC_VERIFY:-0} = 0 ]]
        [[ ${#a[@]} -ge 2*n && ${#b[@]} -ge 2*n && ${#c[@]} -ge 2*n && ${#d[@]} -ge n ]]
        options+=(--prompt-turnover --alternate-prompt-ids "${b[@]:0:n}"
                  --extra-prompt-ids "${c[@]:0:n}" --extra-prompt-ids "${d[@]:0:n}"
                  --extra-prompt-ids "${a[@]:n:n}" --extra-prompt-ids "${b[@]:n:n}"
                  --extra-prompt-ids "${c[@]:n:n}")
    elif [[ ${TC_TURNOVER:-0} = solo || ${TC_TURNOVER:-0} = rounds ]]; then
        [[ ${SUITE:-dev} = dev && $repeats = 7 && ( $n = 2050 || $n = 8192 || $n = 8199 || $n = 21800 ) ]]
        if [[ $TC_TURNOVER = rounds ]]; then
            repeats=$((3 * repeats))
            options+=(--prompt-rotation)
        else
            options+=(--prompt-turnover)
        fi
        options+=(--alternate-prompt-ids "${b[@]:0:n}")
        for file in dev/typescript dev/json held/math held/legal held/extraction; do
            read -ra next_ids <"$file"
            [[ ${#next_ids[@]} -ge $n ]]
            options+=(--extra-prompt-ids "${next_ids[@]:0:n}")
        done
        [[ ${#b[@]} -ge $n ]]
    fi
    run "long$n" --generate "$outputs" "$scalar_head" --long-prefill --prefill-width "$width" \
        --repeat "$repeats" --prompt-ids "${a[@]:0:n}" "${options[@]}"
    exit 0
fi
if [[ ${1:-} = long ]]; then
    # Long diagnostic, one first prediction only. Use the same LRU policy.
    export OMP_NUM_THREADS=8
    for n in 2048 4096 8192; do
        run "long$n" --generate 1 --head-on-first --long-prefill --prefill-width "$n" \
            --repeat 3 --prompt-ids "${a[@]:0:n}"
    done
    exit 0
fi
n=${LENGTH:-128}
g=${GENERATE:-128}
[[ $n = 128 || $n = 512 || $n = 1024 ]]
[[ $g = 128 || $g = 512 || $g = 2048 ]]
if [[ ${1:-} = agent ]]; then
    read -ra a <held/agent
    run agent --generate "$g" --prefill-width "$n" --prompt-ids "${a[@]:0:n}" --repeat 7
    exit 0
fi
panel=(--generate "$g" --prefill-width "$n" --prompt-ids "${a[@]:0:n}")
if [[ $profile = 1 ]]; then
    run solo "${panel[@]}" --repeat 2
    run pair "${panel[@]}" --alternate-prompt-ids "${b[@]:0:n}" --pipeline overlap --repeat 2
    exit 0
fi
if [[ ${1:-} = schedule || ${1:-} = schedule-trace || ${1:-} = quantum ]]; then
    panel=(--generate "$g" --prompt-ids "${a[@]:0:n}")
    : "${REFERENCE:?independent greedy generation.json}"
    lanes=${LANES:-2}
    [[ $lanes = 2 || $lanes = 4 ]]
    sha256sum "$REFERENCE" >>"$OUT/hashes"
    arms=(before mixed after)
    repeats=7
    if [[ $1 = schedule-trace ]]; then
        arms=(mixed)
        repeats=3
    fi
    panel+=(--alternate-prompt-ids "${b[@]:0:n}" --pipeline-requests "$lanes" --repeat "$repeats")
    if [[ $lanes = 4 ]]; then
        panel+=(--extra-prompt-ids "${c[@]:0:n}" --extra-prompt-ids "${d[@]:0:n}")
    fi
    for arm in "${arms[@]}"; do
        mode=overlap
        width=$n
        if [[ $1 = quantum ]]; then
            mode=mixed
            if [[ $arm = mixed ]]; then width=$((n / 2)); fi
        elif [[ $arm = mixed ]]; then
            mode=mixed
        fi
        run "$arm" "${panel[@]}" --prefill-width "$width" --pipeline "$mode"
        python3 -B test/inkling2_small_pipeline.py "$REFERENCE" "$OUT/$arm/pipeline.json"
    done
    exit 0
fi
if [[ ${1:-} = serial ]]; then
    run serial "${panel[@]}" --alternate-prompt-ids "${b[@]:0:n}" --pipeline serial --repeat 7
    exit 0
fi
if [[ ${1:-} = admission ]]; then
    : "${REFERENCE:?}"
    admission "$REFERENCE" "${panel[@]}" --alternate-prompt-ids "${b[@]:0:n}" \
        --extra-prompt-ids "${c[@]:0:n}" --extra-prompt-ids "${d[@]:0:n}"
    exit 0
fi
if [[ ${1:-} = rotation || ${1:-} = capture-decode ]]; then
    run rotation "${panel[@]}" --alternate-prompt-ids "${b[@]:0:n}" \
        --extra-prompt-ids "${c[@]:0:n}" --extra-prompt-ids "${d[@]:0:n}" --repeat 4
    exit 0
fi
run solo "${panel[@]}" --repeat 7
if [[ ${1:-} = solo ]]; then exit 0; fi
panel+=(--alternate-prompt-ids "${b[@]:0:n}")
run reference2 "${panel[@]}" --repeat 2
run pair "${panel[@]}" --pipeline overlap --repeat 7
python3 -B test/inkling2_small_pipeline.py "$OUT/reference2/generation.json" "$OUT/pair/pipeline.json"
panel+=(--extra-prompt-ids "${c[@]:0:n}" --extra-prompt-ids "${d[@]:0:n}")
run reference4 "${panel[@]}" --repeat 4
run four "${panel[@]}" --pipeline overlap --pipeline-requests 4 --repeat 7
python3 -B test/inkling2_small_pipeline.py "$OUT/reference4/generation.json" "$OUT/four/pipeline.json"
