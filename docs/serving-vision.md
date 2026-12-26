# Inline image serving

For Mini use the [latency AR profile](#explicit-deployment-profile).
Mini can also compare two images within one cell budget. For Small use
the [singleton build](#small-singleton-pilot) with one inline PNG or JPEG.
The provider owns typed pixels and spans; codecs, Base64, MIME and chat rendering
stay in serving. No network/image fetch, filesystem input, tool execution, extra
HTTP worker or changes to Keel are introduced.

## Small singleton pilot

Use the source-built Linux host and the separate Small vision installation.
Reserve both idle GPUs under the [pilot rules](performance/small-decode/small-pilot.md).
The following assumes an approved reservation, the pinned Small checkpoint
in `MODEL`, and an operator-supplied standalone key.

```sh
make -j4 serving-native
bash experimental/small/build.sh resident-v s2-v vision
export INKLEBERRY_TOKENIZER_SHA256=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
export INKLEBERRY_WEIGHTS_SHA256=9d2a42b715975f6b595c0b9480f9648f571560fab1212a79e3589209f37a1d0b
export INKLEBERRY_SERVE_CONTEXT_TOKENS=8704
: "${INKLEBERRY_API_KEY:?export a standalone key}"
CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" .build/inkleberry-serve "$MODEL" "$PWD/s2-v/lib/libinkleberry-small.so" 8080 small-vision
```

The weights value identifies the complete vision checkpoint and processor
profile. The CLI enables vision and checks the prepared session before
listening. Start with a clean environment. Leave policy at latency and
refill, slices, prefix caching and tools off. Use model `inkling-small`
and temperature zero. Both Chat Completions and Messages accept a single
user turn containing one inline PNG or JPEG and text. Count the same
messages with `/tokenize` or `/v1/messages/count_tokens`. Image cells count
toward the 8,192 input limit. Allow up to 512 output tokens within context
(default 8,192, maximum 8,704). `INKLEBERRY_SERVE_VISION_CELLS` can lower
the 512-cell cap. Only strict history is supported.

The existing `small` throughput profile remains text only. The remaining
deployment, comparison, Pi and performance guidance on this page applies
to Mini. Keep latency-sensitive text on a separate worker. The
[first text request after an image](design/small-vision-contract.md#s-v5-transition-and-quality-measurements)
reloaded expert weights in both prefill and decode on the pilot GPUs.
[Retention measurements](design/small-vision-contract.md#s-v6-expert-retention)
also show how the preceding text or image prompt affects the next request.
Keep the standard vision build for the pilot. The
[four-use experiment](design/small-vision-retention.md#s-v20-photo-answer-budget)
ended with mixed timing results. The policy remains diagnostic.

For Small image requests, validate the entire returned content when
an application requires an exact answer. The adapter concatenates
model text sections in order. Disabling reasoning delivery suppresses
explicit thinking sections only. An explanation can still appear in
ordinary text. A response ending at the output limit may be incomplete.
See the [S-V17 section audit](design/small-vision-retention.md#s-v17-image-answer-channels)
and [tested one-word questions](design/small-vision-retention.md#s-v18-task-specific-follow-up)
for the scope of the evidence.
See [Small HTTP evidence](design/small-vision-contract.md#s-v4-singleton-http).

## Explicit deployment profile

Set `INKLEBERRY_SERVE_VISION=1` with `INKLEBERRY_SERVE_PROFILE=ar` and
`INKLEBERRY_SERVE_POLICY=latency`. This opt-in selects the qualified
`inkling2-vision-fp32-v1` encoder and `fp8-eager` decoder execution. Default text
servers keep their existing graph/session profile and do not load vision weights.
Vision refuses throughput, prefix cache, refill and sliced prefill rather
than silently changing request arithmetic. Standalone API-key authentication and
explicit gateway-managed loopback policy retain their normal behavior.

The same pinned model includes the encoder/projector. Whole-checkpoint SHA256 and
CPU tokenizer verification remain mandatory in the composition root. The provider
also checks pinned model/processor/template metadata before loading vision roles.

```json
{
  "model": "inkling-mini",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
    {"type": "text", "text": "What is shown?"}
  ]}],
  "max_tokens": 256,
  "stream": false
}
```

Use `/v1/chat/completions` for JSON or SSE (`stream=true`). `/tokenize` accepts the
same model/messages without generation options; its count includes every image
cell and exact template tokens. Counting probes compressed metadata and renders
placeholders but does not decode pixels, admit a generation or touch the GPU.

Only `data:image/png;base64,` and `data:image/jpeg;base64,` are accepted. Base64
must be canonical padded encoding. PNG supports 8-bit RGB/RGBA; JPEG supports RGB.
Inputs are interpreted top-left as decoded; EXIF rotation is not applied. Prepare
upright images before upload. Remote URLs, other formats, system image turns, non-auto `detail`, and stop
strings are rejected. Image count is governed by the selected history policy. User text resembling an image marker is encoded as ordinary text and
cannot manufacture image spans.

## Bounds and lifecycle

Mini defaults to 512 cells of 40 × 40 pixels with no implicit resize or
crop. A 1280 × 640 image fills the default budget. For 1920 × 1080
or larger images, configure [a larger budget](#native-4k-uhd). Image
cells also consume context tokens.

Inline URLs are bounded to 4 MiB and request bodies to 5 MiB. The codec
reserves 32 MiB per image. For images above 512 cells it adds 24 KiB
per cell across the whole image. The retained envelope includes compressed
input, turn storage, decode arena and provider attachment reservation.
The envelope limit is 256 MiB when configured for up to 512 cells and
448 MiB for larger configurations. Existing retained,
queued and per-principal limits still bound concurrent ownership. JSON metadata
parsing is serialized on the loop; full decoding and native encoding run on the
single inference worker after admission. Image work can delay queued text work;
this is not concurrent image/text GPU execution.

Malformed Base64/headers return 400, unsupported image encodings 415, declared
image/codec bounds 413 and exhausted allocation 503. Decode failure is a request
rejection, not session poison. The existing deadline/cancel/disconnect lifecycle
and cleanup-gated retirement govern the image request. Decode itself is bounded
CPU work; native encoder cancellation retains its existing block/query-tile
checkpoints. An HTTP disconnect never frees pixels still borrowed by a worker.

The narrow image companion table leaves the existing text/tools table unchanged.
The parser selects it explicitly; its base table is the same output parser for
regular/SSE raw tokens. No codec types enter the provider, model math or public
core ABI. Installed serving SDK consumers must rebuild for the extended HTTP
configuration struct; core provider ABI 1.x layouts remain unchanged.

## Reproduction and tests

`make serving-http-check serving-http-install-check service-package-check` runs
text and image real-socket regressions, including the installed SDK consumer.
`make image-fuzz-smoke` exercises bounded codec allocation, malformed compressed
bytes and allocation failure with ASan/UBSan. `make lint release-check` checks
pins, source membership, formatting and package contents. `stb_image` is pinned
in `config/serving-dependencies.json`, compiled only for PNG/JPEG, and distributed
under its retained MIT notice. No runtime image codec package is installed.

Native packaged qualification is recorded separately from these CPU/double tests.
It must verify the exact model/source/package, screenshot answers, count/usage,
JSON/SSE, authentication, disconnect recovery and server restart. Passing fake
HTTP tests alone does not establish image understanding or native resource safety.
Larger-image admission is discussed below.

Two fresh starts of the extracted Linux CUDA package on RTX PRO 6000 passed all
three pinned screenshot questions, with matching JSON/SSE answers and token
usage. Authentication, disconnect recovery, text recovery and clean shutdown
also passed on both starts. See [the qualification results](validation/vision-http-2026-12-10.json)
for the source and artifact hashes, launch settings and timings.

## Mixed image and text latency

One RTX PRO 6000 Blackwell Max-Q served one image followed by one text request.
For each size, five pairs measured text queue time while the image finished and
five pairs measured disconnect-to-retirement time. The client disconnected 50 ms
after observing an active image job. All cancelled requests reached cleanup and
the text probe matched its baseline. Disconnect timing includes metrics polling
and covers this early interruption point.

| Serving build | Image cells | First native output | Text queue | Disconnect to retirement |
| --- | ---: | ---: | ---: | ---: |
| Packaged | 512 | 395 ms | 683 ms | 4.9 ms |
| Experimental | 512 | 385 ms | 674 ms | 5.7 ms |
| Experimental | 1,024 | 771 ms | 1,135 ms | 5.7 ms |
| Experimental | 2,048 | 1,678 ms | 1,948 ms | 5.9 ms |

Values are medians. First native output includes codec work, encoding and
decoder prefill. The [encoder-only run](validation/vision-fp32-2026-12-10.json)
measured 306, 641 and 1,429 ms at those three sizes. The experimental build
raised the cap and decode arena in isolation. Keep the 512-cell serving cap for
interactive use because larger images substantially increase the queued text
delay on the singleton worker. [Raw samples](validation/vision-mixed-latency-2026-12-10.json)

## Images returned by tools

With vision enabled, declare a function tool and retain its assistant tool call
in the conversation. Return a tool message with the same `tool_call_id` and an
array of text and inline `image_url` parts. The template frames the image as a
tool message with the matched function name. The existing one-image and 512-cell
limits apply to the entire request. Unknown and duplicate tool results are
rejected before provider execution. The same history works with `/tokenize`,
JSON completions, and SSE.

On RTX PRO 6000, the extracted package called `take_screenshot`, accepted the
512-cell screenshot with the generated call ID, and read “Inkleberry Finn” from
the image. The rendered reference, tokenizer endpoint, JSON usage and SSE usage
all counted 652 prompt tokens. JSON and SSE returned the same answer.
[Qualification record](validation/vision-tool-result-2026-12-10.json)

Pi 0.73.1's OpenAI adapter sends the tool result text with its call ID and puts
the screenshot in a separate user message. Inkleberry accepts that user image
after the pending tool calls have closed and renders it with its user role.
Strict mode applies its one-image cap to the full request history.

The extracted RTX package served an unmodified Pi 0.73.1 streaming client.
It called the screenshot tool, read “Inkleberry Finn” from the image, then
answered “A straw hat with a red band” in a follow-up that retained the same
image in conversation history. All three requests returned HTTP 200.
[Pi qualification record](validation/pi-image-followup.json)

Set `INKLEBERRY_SERVE_VISION_HISTORY=latest` with vision enabled to retain the
newest screenshot in a tool-enabled conversation. Earlier image positions
become “[Earlier screenshot omitted]” text in their original message roles.
The same selection applies to token counting and streamed or collected
responses. Earlier attachments must use the permitted inline data URL envelope.
Only the retained image is decoded. The request size and 512-cell bounds still
apply. The default `strict` policy rejects requests with multiple images.

Stock Pi 0.73.1 made two successive screenshot tool calls on the packaged
RTX server. It read “Inkleberry Finn” from the first screenshot and identified
the second as red while Pi still sent both images. Median text queue time was
651.3 ms with automatic selection and 650.9 ms with a single image and an
explicit history marker. Each arm ran five times with the same rendered prompt.
[Pi and latency evidence](validation/pi-latest-screenshot.json)

For long Pi 0.73.1 sessions, load the optional extension with
`pi -e /path/to/inkleberry/tools/pi/screenshot_compaction.js`. It applies to
the `inkleberry` provider's `inkling-mini` model using OpenAI Chat Completions.
The extension replaces older screenshots before serialization to HTTP and
keeps the original Pi conversation on disk. A request may lose older turns
when it reaches the 64-message or 5 MiB limit. It drops a prefix only at a user
turn boundary with no outstanding tool calls, preserving the initial
instructions, the newest image, and its tool history. If those cannot fit,
the normal server limits still apply. The server may also reject an image
that exceeds 512 cells or a prompt that exceeds model context.

To replay the 20-screenshot socket qualification, run
`tools/pi/qualify_screenshot_compaction.mjs` with the same loopback fixture
and environment as `repeat_screenshot.mjs`. This client installs the extension's
request hook via Pi's SDK and uses the fixture's `test-key`.

The packaged RTX server answered all 20 alternating screenshot turns with
strict mode enabled and the Pi extension installed on the client. The
loopback fixture also passed four intervening text turns and a server-recorded
cancellation followed by a successful text request.
[Compaction qualification](validation/pi-screenshot-compaction.json)

## Before-and-after screenshots

Set `INKLEBERRY_SERVE_VISION_HISTORY=compare` with vision enabled. Put both
inline PNG or JPEG screenshots in one user message, surrounded by ordinary
text identifying the before and after images. Inkleberry preserves their order.
The pair shares the configured cell budget, 512 by default. Two 640×640 screenshots use 256 cells each.
`/tokenize` counts both images, and JSON and streaming completions report the
same prompt usage. Pi's standard latest-screenshot workflow continues to use
its separate latest policy.

See [the comparison design](design/two-image-comparison.md) for admission,
feature ownership and qualification.

On RTX PRO 6000, the extracted package returned “red blue” and “blue red” when
the same two synthetic panels were reversed. Both responses matched across
JSON and SSE and used 578 prompt tokens, with exact token IDs verified against
the pinned checkpoint template. Across five repetitions per arm, median text
queue time was 550 ms for two 256-cell images and 644 ms for one 512-cell
image. These timings describe the tested prompts and output budget.
[Qualification record](validation/vision-comparison-2026-12-11.json)

### Compare screenshots from Pi

Load the opt-in command extension in Pi 0.73.1:

```sh
pi -e /path/to/inkleberry/tools/pi/screenshot_compare.js \
   -e /path/to/inkleberry/tools/pi/screenshot_compaction.js
```

Select the image-capable `inkleberry` provider's `inkling-mini` model pointed
at a server running the `compare` policy. Enter `/compare-screenshots` and
provide the before and after file paths when prompted. A question can follow
the command, for example `/compare-screenshots Which controls moved?`.
Relative paths resolve from Pi's working directory. PNG and JPEG are
supported, and the same shared 512-cell limit applies. Two 640×640 files
fit. Pi sends both images and their labels in one separate, authenticated
request and displays the completed answer. Ordinary turns still use the
compaction extension separately. The comparison images and answer stay out
of Pi's conversation history.

## Native 4K UHD

The default remains 512 cells. On a dedicated vision server, set
`INKLEBERRY_SERVE_VISION_CELLS=5184` to admit one native 3840×2160 image.
The server processes the original pixels. It computes
`ceil(width/40) × ceil(height/40)` cells and requires the configured text
context to exceed the image budget. Leave room for chat framing, the prompt,
and generated tokens. The default 8,192-token context fits one UHD image and
a short conversation.

The cell limit covers the entire request, including in comparison mode.
Two full UHD images exceed 5,184 cells. The 4 MiB inline data URL and
5 MiB request-body limits still apply. If an image exceeds the byte limit,
use a more compact PNG or JPEG without changing its dimensions.

Larger inputs reserve more decoder and codec memory and can delay text on
the same worker. Keep the 512-cell default for interactive workloads that
share a worker with vision.

## Client-independent vision evaluation

Run the exact-answer suite against an isolated, authenticated Inkleberry
listener. Fixture generation uses Chrome or Chromium and ImageMagick 7.
The generator makes two synthetic browser dashboards and pins every PNG by
SHA-256 in the manifest. The dense-table variants preserve the original UHD
frame, downscale to 1080p, or crop the relevant region at native resolution.
The abstention cases ask for a missing row, a field absent from the table, or
a banner outside the crop.

```sh
python3 tools/vision_eval_fixtures.py --chrome /path/to/chrome --output /tmp/ifn-vision-suite
python3 tools/qualify_vision_http.py \
  --url http://127.0.0.1:8080 --key-file /path/to/test.key \
  --suite /tmp/ifn-vision-suite/suite.json --output /tmp/ifn-vision-results.json
```

Use the 5,184-cell opt-in to run every resolution in the generated suite.
The tool checks usage against `/tokenize`, scores the final answer exactly
with case, whitespace and trailing sentence punctuation normalized, and
records output limits separately from wrong answers. It checks text recovery
and returns a nonzero exit code when a case fails, preserving the report.
The tool accepts one or two checksum-pinned inline images per case, and the
manifest can reference other authorized local screenshots. Keep private
fixtures and reports outside source distributions.

## Keep interactive text responsive

Use the default 512-cell budget on a shared interactive vision listener.
Crop to the relevant region at native resolution when the question concerns
a small table, panel or dialog. Route full-resolution image requests explicitly
to a dedicated vision instance when the whole frame matters. Assign its
service instance a separate port, key and GPU UUID using the existing
[service package](serving-package.md). On a single-GPU Spark, use a separate
host for dedicated UHD if interactive text must stay responsive. Two ports on
one GPU still contend for device resources.

The GB10 package at revision `ab865f7` answered 21/21 synthetic screenshot
questions, including 6/6 at each of 512, 1,296 and 5,184 cells and 3/3 expected
abstentions. With a 512-token generation limit, median native first output was
0.73 s, 2.00 s and 17.24 s, respectively. Median text queue wait on the shared
worker was 1.59 s, 4.75 s and 20.03 s. One active UHD stream disconnected
before first output, retired in about 31 ms and left the next text probe
healthy. The results characterize this workload and device.

Add `--probe-text` to the suite command to record an idle text baseline and
per-case text response time. The probe starts after the vision listener
reports an active job. Use otherwise idle test listeners. Run once against
the shared listener, then repeat against the same vision setup with
`--text-url http://127.0.0.1:8081 --text-key-file /path/to/text.key` for a
separate text listener (use a loopback SSH forward if needed). Use a new
report path each time. These client-side measurements include queueing and
text generation. Compare like workloads and check that image scores stay
intact. An unobserved overlap or an incorrect text response fails the probe.

A two-Spark run of the same packaged `ab865f7` build and pinned checkpoint
kept vision on one Spark across both trials. The other Spark served text in
the dedicated trial. All 21 image cases and all 21 overlapping text probes
passed in each trial. Client-side medians through loopback SSH forwards were:

| Image input | Shared text response | Dedicated text response | Shared image response | Dedicated image response |
| --- | ---: | ---: | ---: | ---: |
| 512-cell crop | 1.73 s | 0.23 s | 1.72 s | 1.76 s |
| 1,296-cell 1080p | 4.89 s | 0.24 s | 4.92 s | 5.26 s |
| 5,184-cell 4K | 20.51 s | 0.23 s | 21.00 s | 20.75 s |

The dedicated text listener's idle probe took 0.26 s. This test sent one
text probe per image and used distinct physical GPUs.
