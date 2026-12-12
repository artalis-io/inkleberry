# Inkleberry Finn v0.4.1

Inkleberry Finn now accepts native 3840 × 2160 screenshots for Inkling-2-Mini
with a 5,184-cell opt-in. The packaged shared-worker default is 512 cells.
Images use the existing typed ABI and return text through the existing HTTP
and SSE APIs.

On a dedicated latency/AR vision worker, enable UHD with
`INKLEBERRY_SERVE_VISION=1` and `INKLEBERRY_SERVE_VISION_CELLS=5184`.
Keep enough context for the image, prompt, and answer. Use crops on a shared
worker when the question concerns a small part of a screenshot.
See the [vision serving guide](serving-vision.md).

The release also adds the client-independent screenshot evaluator and
overlapping text probe, rejects incomplete image-adapter configuration at
startup, and saves a JSON report when vision preflight fails.

## Qualification

The qualification record accompanying the release archives lists the checks
for the exact release revision. Earlier model-backed results on revision
`ab865f7` are documented separately in the [serving guide](serving-vision.md).
The packaged GB10 run passed 21/21 screenshot tasks. The RTX PRO 6000 run
passed 20/21, with one 1080p response reaching the output limit. Both
passed all six native UHD cases. On the two-Spark comparison, median text
response during UHD fell from 20.51 s on the shared worker to 0.23 s on the
dedicated text GPU. UHD image responses took approximately 21 s in both trials.
