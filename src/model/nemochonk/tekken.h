/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_TEKKEN_H
#define IFN_NANO_TEKKEN_H
#include "ifn_chat.h"
#include <stdbool.h>
typedef struct ifn_nano_vocab ifn_nano_vocab;
/* Immutable ordinary byte vocabulary. Control IDs are handled by the prompt
 * adapter. Decoded byte spans borrow the vocabulary through close. */
ifn_status ifn_nano_vocab_open(const char *, const ifn_options *, ifn_nano_vocab **);
void ifn_nano_vocab_close(ifn_nano_vocab *);
ifn_status ifn_nano_decode(const ifn_nano_vocab *, uint32_t, const void **, size_t *);
int32_t ifn_nano_rank(const ifn_nano_vocab *, const void *, size_t);
/* Ordinary text only. Caller owns exclusive scratch. A zero capacity count
 * probe returns IFN_BUFFER_TOO_SMALL for nonempty input. */
ifn_status ifn_nano_encode(const ifn_nano_vocab *, ifn_tokenizer_scratch *, const char *, size_t,
                           uint32_t *, size_t, size_t *);
/* One user turn, no tools, settings, system message or assistant prefix. */
ifn_status ifn_nano_prompt(const ifn_nano_vocab *, ifn_tokenizer_scratch *, const char *, size_t,
                           uint32_t *, size_t, size_t *);
/* Normalized v15 plain text. Optional system, then alternating user and
 * assistant ending in user. Low/high/max only. At most 1024 messages and
 * 65536 content bytes. Input spans must remain immutable and disjoint from
 * exclusive scratch/output through both passes. Short outputs are untouched. */
ifn_status ifn_nano_conversation(const ifn_nano_vocab *, ifn_tokenizer_scratch *,
                                 const ifn_chat_message *, size_t, uint32_t effort, uint32_t *,
                                 size_t, size_t *);

/* Zero-initialize per reply. Single owner. Only ordinary answer tokens
 * are visible. A later error cannot retract a previously accepted prefix.
 * Require done before accepting a complete reply. Discard on failure. */
typedef struct {
    size_t count;
    bool thinking, done;
    ifn_status failure;
} ifn_nano_reply;

ifn_status ifn_nano_reply_push(ifn_nano_reply *, uint32_t, bool *visible);
/* Validate a complete plain reply (optional leading THINK region, text,
 * EOS). On success only [start,count-1) is visible. No partial replies. */
ifn_status ifn_nano_answer(const uint32_t *, size_t count, size_t *start);
#endif
