/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_TEKKEN_H
#define IFN_NANO_TEKKEN_H
#include "ifn_core.h"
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
#endif
