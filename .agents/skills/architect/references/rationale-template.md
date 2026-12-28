# Design package template

One page of prose plus the sketch. Replace the italic notes with content.

## Problem

*One paragraph: what we're building, and which existing constraints
(governing ADRs, existing types, callers that can't break) make the shape
non-obvious.*

## Usage (caller's view)

*Written first. The quickstart a consumer would read, plus 2–3 realistic
call sites. What they import, what they call, what comes back. The sketch
below is derived from this.*

## Shape

*The recommended architecture: `eqx.Module` field sketch, classmethod
signatures, module map. Name the load-bearing decisions and which ADRs
each honors or proposes to change. State what the design deliberately does not
do.*

## Synthesis decision

*Leave this section blank until independent review. Record the chosen design,
elements adopted from other candidates, and reasons for rejecting alternatives.*

## Tradeoffs accepted

*One bullet per tradeoff, in the form "we accept X in exchange for Y".
Include anything a future reader might mistake for an oversight.*

## Alternatives considered

*Describe another shape and why it lost. Keep alternatives explored by this candidate separate from the independent synthesis.*

## Open questions and risks

*Questions for the maintainer, phrased so an answer resolves them. Include
any numerical-method choice deferred to a benchmark, with the benchmark
plan.*

## Proposed ADR

*Identify the decision, constraints, alternatives, evidence, authority and reopening conditions.
Mark any unresolved changes as proposals. The project generates the decision index from the records.*
