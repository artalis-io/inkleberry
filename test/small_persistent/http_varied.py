# SPDX-License-Identifier: Apache-2.0
"""Deterministic prompt pairs for Small HTTP cancellation and replay."""


def cases(chat, json_rows=410):
    # The long documents exercise different token distributions. Measure their
    # actual template-inclusive sizes using the isolated response usage.
    for index, (name, task, document, repeats, delay, cut) in enumerate(
        (
            (
                "prose",
                "Write a detailed travel diary of a year in Budapest, one entry per day.",
                "The morning train arrived at the station.\n",
                112,
                0.25,
                8,
            ),
            (
                "hungarian",
                "Írj részletes, legalább 2000 szavas mesét egy dunai hajóútról.",
                "A hajó reggel indul a kikötőből.\n",
                206,
                0.5,
                24,
            ),
            (
                "code",
                "Write a full TypeScript implementation of an AVL tree with tests.",
                "int increment(int n) { return n + 1; }\n",
                366,
                0.85,
                48,
            ),
            (
                "json",
                "Write a JSON array of 500 different cities with their countries.",
                '{"region":"west","status":"ready"}\n',
                json_rows,
                1.25,
                64,
            ),
        )
    ):
        survivor = chat(task, 192 + index * 64)
        incoming = chat(
            "Reference material:\n"
            + document * repeats
            + "\nList the integers 1 through 1000 in order, one per line.",
            96 + index * 32,
        )
        yield name, survivor, incoming, delay, cut


def verify(channels, baseline, *, partial=False):
    for name in ("content", "reasoning_content"):
        actual = channels[name]
        expected = baseline[name]
        if not (expected.startswith(actual) if partial else expected == actual):
            raise ValueError(f"{name} diverged from isolated execution")
    if not any(channels.values()):
        raise ValueError("empty stream")
