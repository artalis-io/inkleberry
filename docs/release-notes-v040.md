# Inkleberry Finn v0.4.0

This release brings Inkling-2-Mini vision input to the native provider,
OpenAI-compatible HTTP serving, and Pi. It includes a pinned FP32 vision
encoder and projector with bounded image admission and the existing decoder
and request lifecycle.

- Send inline PNG or JPEG alongside a user prompt, including through JSON or
  SSE. `/tokenize` uses the same rendered input and counts every image cell.
- Use Pi screenshot tool output and optional history compaction to retain the
  newest screenshot in ordinary conversations.
- Use the explicit comparison policy and Pi command to compare two labeled
  screenshots. Both images share 512 cells. Two 640×640 screenshots fit.

Select an isolated latency server with the pinned Inkling-2-Mini checkpoint
and the tokenizer and checkpoint SHA-256 settings described in the
[serving guide](serving-vision.md). Enable vision and comparison explicitly.

```sh
export INKLEBERRY_SERVE_PROFILE=ar
export INKLEBERRY_SERVE_POLICY=latency
export INKLEBERRY_SERVE_VISION=1
export INKLEBERRY_SERVE_VISION_HISTORY=compare
bin/inkleberry-serve --check-config
bin/inkleberry-serve --serve
```

With the extracted source distribution, load both optional Pi extensions,
select the image-capable Inkleberry model, and enter `/compare-screenshots`.

```sh
pi -e /path/to/inkleberry-source/tools/pi/screenshot_compare.js \
   -e /path/to/inkleberry-source/tools/pi/screenshot_compaction.js
```

## Qualification

The packaged FP32 path has been exercised on an RTX PRO 6000 Blackwell Max-Q.
[Seven native Pi cases](validation/pi-comparison-2026-12-11.json) at 640×640
covered changed text, a moved control, a small status label, both image orders,
identical screenshots, and a follow-up that retained only the newest image.
The dated receipt records the exact package used. See the release asset
`qualification.json` for the checks executed on the final tagged artifacts.

The evidence covers inline screenshot input and text output. Vision serving
uses eager single-request execution. Keep the 512-cell limit for interactive
serving. The qualification scope is RTX PRO 6000 and Pi 0.73.1.
