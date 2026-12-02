------------------------ MODULE CancelData ------------------------
\* Generated from the real C API; do not edit.
EXTENDS Naturals
CancelNext(s) == CASE s = 0 -> 1
                 [] s = 1 -> 1
                 [] s = 2 -> 2
                 [] s = 3 -> 3
Decision(s) == CASE s = 0 -> 1
                 [] s = 1 -> 2
                 [] s = 2 -> 3
                 [] s = 3 -> 3
==================================================================
