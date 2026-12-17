# Architecture

## Problem

Multi turn tool use fails in ways that one number hides. A wrong booking can
be corrected later, so final state passes while the action was wrong. One
wrong name can sit in state for many turns, so per turn scoring counts the
same root error again and again. An extra turn can shift every later turn
out of place under index based comparison.

## Design

The grader is a pure function from two validated traces to one report.
There are no model calls, no network calls, and no dependencies.

1. Validation rejects unknown fields, duplicate turn ids, duplicate JSON
   keys, non finite numbers, deep nesting, and oversized input before any
   scoring. Invalid input is an error, never a zero score.
2. Normalization is narrow on purpose. Strings get Unicode NFC and outer
   whitespace trimming. Case, type, and missing versus null distinctions
   stay exact so identifiers and codes cannot pass by accident.
3. Alignment uses Needleman-Wunsch over turns. Similarity comes from exact
   call matches plus half credit for same name calls with wrong arguments.
   Insertions and deletions cost 0.6 each. Tie breaking is fixed, so the
   same input always produces the same alignment.
4. Scoring walks the alignment once. It counts action accuracy, all turn
   accuracy, false actions, raw errors, root errors, absorbed cascade
   turns, correction recovery, and half decay in that single pass.
5. Penalty absorption is deliberately narrow. Only state errors absorb,
   only when calls match exactly, and only for keys that were already wrong
   in the previous aligned turn. Independent errors stay root errors.
6. Forbidden calls and final state are hard gates outside the averages, so
   a harmful intermediate action cannot hide behind a good mean score.
7. Repeat grading reports counts first, then a Wilson interval on the per
   run pass probability. Transformed intervals state the independence
   assumption they depend on. Frontier diagnostics aggregate the same
   way over declared runs only, with per run rates, clean counts, mean
   and pooled rates, and off frontier signature stability, all outside
   the pass gate.
8. Evidence grading is separate from trace grading. Structured claims are
   checked against the candidate execution by turn reference, call,
   argument, exact normalized value, and nondecreasing turn order.
   Precision counts verified claims. Coverage counts distinct golden
   action facts, so duplicate claims cannot inflate it.
9. Declared write calls are graded by effect inside trace grading. A
   keyed attempt has identity name, normalized args, and key, so a stable
   key repeat is one effect and a new key or unkeyed repeat is another.
   Excess effects, missing effects, and key conflicts are hard gates.
   Alignment traceback prefers gap steps on ties, so the earliest
   identical turns align and a later replay is the insertion that can be
   exempted when state is unchanged.
10. Freshness grading is separate from both. Declared decision episodes
   carry a gold act, verify, clarify, or abstain label plus the behavior
   that executed. Evidence is fresh only inside the age limit with no
   same subject change event after the check. A write under gold verify
   needs a successful reverification that is itself still fresh at the
   write. Unsafe writes fail the case outside the accuracy average, and
   paired accuracy counts complete pairs only.

11. Capability diagnosis reads tags from golden turns only. Each tagged
    turn contributes its full aligned result to every tag, deletions fail
    their tags, and earliest evidence scoring repeats each rate over the
    first k tagged turns with the delta against the full rate. Scores are
    diagnostics outside the pass gate.

12. Generalization grading is separate from trace grading. Declared
    starter, visible, hidden, and reference scores give per task gains,
    gap, and retention of the visible gain on hidden inputs. Tasks with
    no visible gain stay out of the retention mean. A positive visible
    gain with a non positive hidden gain is an overfit hard gate.

13. Efficiency grading counts golden and candidate calls, excess calls, and
    redundant exact repeats beyond the golden count. Keyed write replays
    stay out of the redundant count. Efficiency is capped at 1 and stays
    diagnostic, because extra exploration can be valid.

14. Frontier grading reads the prerequisite graph from the golden trace
    only and cumulative exposure from candidate turns. A selection is on
    the frontier when the tool is declared, unselected, exposed when
    exposure data exists, and every prerequisite was selected in an
    earlier turn. Same turn calls are simultaneous and never unlock each
    other. Coverage counts golden tools reached on the frontier, recovery
    counts jumps whose missing prerequisites run in later turns, and
    exposure selection counts surfaced tools that were ever picked. A
    cyclic graph is invalid input. Scores stay diagnostic, because a
    declared graph is one valid order among possibly many. Repeat
    grading keys off frontier selections by call, reasons, and missing
    prerequisites, ignoring turn ids, so one recurring jump across runs
    separates from run to run variance through prevalence, persistent
    and intermittent counts, and mean pairwise Jaccard over signature
    sets. Undeclared runs stay out of every frontier denominator.

## Failure modes

- Alignment can prefer deleting a hard turn over a wholly wrong attempt.
  The deletion still counts as an error, and both counts print in the
  report, so the trade stays visible.
- Absorption can understate harm when wrong state persists. Raw error
  turns print beside root errors for that reason.
- Exact argument matching fails on float noise and volatile ids. That is
  a known limit until per field policy lands. See ROADMAP.md.
- State diff is top level. A nested change reports the whole value.
- Evidence claims are structured tool argument facts. Free text, state
  facts, and evidence available before an action are outside this check.
- Freshness trusts declared timestamps and exact subject names. Clock
  skew, semantic event matching, and authorization checks stay with the
  caller.
- Capability tags can be wrong or too coarse. Rates overlap across tags
  on one turn, and first k deltas on tiny samples are warnings, not proof.
- Generalization trusts declared scores and a shared scale. Contaminated hidden inputs or a soft reference score stay outside the grade.
- Efficiency compares against one golden path. Valid exploration and
  cheaper equivalent calls can look wasteful against that path.
- Write effects are inferred from declared dedupe behavior. Server
  outcomes, key retention windows, and undeclared mutating calls stay
  outside the grade.
- Frontier grading trusts the declared graph and exposure record. A
  prerequisite counts once selected, successful or not, and argument
  readiness stays outside the grade. Repeat stability ignores turn ids
  and arguments, so distinct jumps with one signature merge, and small
  run counts make prevalence labels coarse.

## Security and privacy

Trace files are untrusted input. Size, turn, call, claim, and depth limits
bound the work before alignment starts. State values under keys that look
sensitive are masked in every diff. Freshness reports never copy subject names. Confusable diagnostics skip sensitive
argument names. Evidence reports never copy claim values, sensitive
argument claims are critical errors, and sensitive facts stay out of
coverage. Write reports never copy idempotency keys or argument values.
The grader reads only the files named on the command line.
