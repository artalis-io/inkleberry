# Repeated screenshots in a Pi conversation

Pi 0.73.1 resends earlier image messages when the conversation advances. In
a loopback test with Inkleberry's HTTP fixture and the unmodified Pi OpenAI
adapter, the first screenshot follow-up returned HTTP 200. Adding a second
tool call and screenshot produced two user images and two distinct, matched
tool-call IDs. The server returned HTTP 400. Replacing the earlier screenshot
with text in Pi's input history kept both tool calls and returned HTTP 200.

The HTTP server and Pi serializer were real. The model was a CPU test double,
the second assistant tool call was scripted, and the two synthetic PNGs used
one and two image cells. This isolates the image-count limit from the cell
budget. The test did not measure GPU latency.

## First implementation

Add an explicit serving history policy for clients that need to keep taking
screenshots. It admits the latest image in a tool-enabled conversation and
replaces earlier image parts with a fixed text marker in their original
message. Preserve surrounding text, message roles, tool-call IDs and ordering.
Apply the same policy to direct images in tool messages and Pi's separate user
image messages. The default continues to reject multiple images. Clients that
need the model to compare two screenshots should retain both and wait for
explicit multi-image support.

Validate the complete conversation and match all tool results before selecting
an attachment. Check the type and envelope of every declared image part.
Run media probing and decoding only for the selected image, and charge it
against the existing 512-cell limit. Reject an oversized or malformed selected
image. Keep existing request-body limits and validate history size before
traversal. An omitted image is not decoded or fetched. Return a bounded
error if Pi's replay exceeds the body or context limits even with this policy.

Use the same selection and marker rendering for token counting, JSON and SSE.
Keep the provider request at one typed image and one span. Native image
ownership, cancellation and retirement use the existing paths.

## Acceptance

- Run stock Pi with two successive screenshot results and confirm it reads
  the newer screenshot while still receiving the earlier text conversation.
- Assert that tool-call IDs remain intact. Reject unmatched results and
  image parts in unsupported roles, including earlier parts that would
  otherwise be omitted.
- Check the default rejection mode and the explicit history policy. Cover
  malformed selected images, more than two screenshots, the exact 512-cell
  boundary and the request-body limit.
- Compare token counts and generated usage for the same retained history.
  Cancel an image request and confirm the next text request succeeds.
- On the reserved RTX, compare one image against one selected image plus an
  omitted screenshot in the same conversation, with comparable text lengths.
  Measure repeated text queue delay, image first output and disconnect to
  retirement. The existing packaged 512-cell baseline queued text for a
  median of 683 ms. That is a comparison point, not a result for the new
  policy. [Baseline samples](../validation/vision-mixed-latency-2026-12-10.json)

The replay client is `tools/pi/repeat_screenshot.mjs`. Build
`.build/serving-http-host`, launch it with `IFN_HTTP_TEST_IMAGES=1`, and set
`IFN_PI_BASE_URL` to its printed loopback port with the `/v1` suffix.
Set `IFN_PNG` and `IFN_PNG_SECOND` to two small synthetic RGB PNG files.
Set `IFN_PI_CLIENT_ROOT` to the directory containing the pinned Pi
`node_modules` installation. The client asserts the four-status sequence
200, 200, 400, 200 and verifies both tool-call IDs in the rejected request.
