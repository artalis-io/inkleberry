/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
#ifndef IFN_NANO_PREFIX_H
#define IFN_NANO_PREFIX_H

/* Lifecycle controls for forced prefixes of [1, 42, 17, 42, 2047].
 * Fixed per build, never selected from observed request output. */
#ifdef IFN_TREE_RMS_CONTROL
#if !defined(IFN_NANO_VECTOR_TRIAL) || !defined(IFN_FIXED_REPLAY_CONTROL)
#error "B1 prefix controls require the fixed vector replay build"
#endif
enum { IFN_PREFIX_FIRST = 1035, IFN_PREFIX_SECOND = 2142, IFN_PREFIX_FIFTH = 1050 };
#else
enum { IFN_PREFIX_FIRST = 1468, IFN_PREFIX_SECOND = 1010 };
#endif

#endif
