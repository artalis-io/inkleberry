# Request deadline and transport safety-cutoff ordering

The serving lifecycle owns the request deadline and preserves the first stop
cause. A concrete network timeout is a safety cutoff, not a second authority that
may preempt the same-duration serving budget. No model, inference, sampling,
request cancellation or sealed-success policy changes here.

The production composition supplies the same whole-millisecond duration to the
HTTP deadline and transport. Serving records a nanosecond request-head timestamp.
The adapter must record that timestamp before sampling its transport clock,
including requests without a body reader. It then uses
`floor(sample_ns / 1,000,000) + duration_ms + 1` as its integer-millisecond cutoff.
The extra tick is conservative rounding, not a scheduling grace period chosen
from measurements. Checked uint64 addition refuses an unrepresentable cutoff
before suspension or application admission; zero duration is invalid.

For monotonic, equally paced clocks and `start_ns <= sample_ns`:

```text
start_ns + duration_ms * 1,000,000
  < (floor(sample_ns / 1,000,000) + duration_ms + 1) * 1,000,000
```

Thus an equal-duration transport timeout cannot expire before the serving
deadline. Request-body reading is already included in the earlier head timestamp;
the safety cutoff is sampled only after that timestamp and metadata are ready.
The serving deadline itself is not extended. Other network adapters must provide
equivalent conservative ordering; no Keel types or timer policy enter inference.

Once closure is reported, HTTP polls the lifecycle before generic retirement.
The expired serving deadline therefore gets its normal opportunity to establish
the stop cause. A genuine client cancellation before expiry remains cancellation;
a successful native result sealed before a late stop retains the existing
settlement policy. Delayed callbacks do not rewrite an already established cause.

This prevents the identified precision/order race. It is not a hard real-time
preemption or a guarantee against stopped clocks, OS starvation or an unreturning
GPU/driver. Cancellation is cooperative; handle retirement and supervision keep
their existing contracts. The transport can still abort a streaming response
without a normal finish or `[DONE]`; it must not fabricate a completed generation.

Verification reuses the deadline scope: actual-C arithmetic exports, overflow and
missing-rounding mutations, a general Lean ordering theorem, the existing
TLA+ first-cause/late-success models and barrier-controlled C cancellation races.
A real CPU HTTP regression selects equal 20ms budgets for 100 paced streams and
requires deadline-only outcomes plus cleanup. Existing HTTP tests selected a 5s
transport cutoff with a 2s serving deadline and did not expose this boundary.
Source mappings pin the adapter/helper/clock-ordering contract; generation cannot
refresh those hashes. A fresh integrated GPU endurance pass remains mandatory.
