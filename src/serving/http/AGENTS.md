# HTTP serving protocol/coordinator

Consume the public lifecycle and generic transport interfaces only. No Keel
headers, symbols, async objects, sockets or loop types. The network table is
injected by the composition root. JSON belongs here, not in inference or the
lifecycle core. Use the independently pinned parser with bounded explicit storage.

Copy all admitted input spans; response data and native ownership retire
independently. Preserve defaults, native finish reasons and usage counts. Unknown
options and contradictory limits fail explicitly. Do not commit success headers
before native input validation. Replaying a failed write is forbidden.
