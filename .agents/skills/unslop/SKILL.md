---
name: unslop
description: >-
  Edit prose without changing normix mathematics. Use for README, docs,
  docstrings, dev-notes, PR descriptions, rules and skills. Also use for
  requests to unslop, remove AI phrasing or write plain, simple or
  STE-style (ASD-STE100) English.
---

# Unslop

Choose the [writing register](references/writing-registers.md) for the audience before editing.
Check the facts, mathematics and sources first. Preserve the author's tone.

## normix carve-outs (override the patterns below)

- Keep em dashes for mathematical asides. Avoid clusters of dashes.
- Colons can introduce equations, definitions or lists.
- Keep technical uses of "vector", "multimodal", "substrate", "primitive" and "API surface".
- Keep mathematical "we" and "Note that" when they clarify a step or subtlety.
- Preserve calibrated uncertainty in design history. The [why skill](../why/SKILL.md) distinguishes records from inference.
- Match existing headings. Prefer sentence case on new pages.

## Patterns to detect and fix

- Replace promotional claims and vague praise with the mechanism or a measurement.
- Cite the source for claims such as "it is well known". Remove unsupported claims.
- Cut generic introductions, conclusions, chatbot phrases, flattery and knowledge-cutoff disclaimers.
- Remove empty commentary such as "highlighting the importance of robustness".
- Give each sentence one idea. Name the actor and use a direct verb.
- Prefer "uses" to "leverages" and "is" to "serves as".
- Cut redundant adverbs, stacked hedges and filler such as "it is important to note that".
- Avoid forced contrasts, artificial groups of three and false ranges.
- Use bold lead-ins only when the text adds information. Use straight quotes. Omit decorative emojis.

## Math writing (normix additions)

- Define each symbol at first use on the page or link to its definition.
- State the domain of every formula. Use LaTeX per `.cursor/rules/coding-conventions.mdc`.
- Use `:math:` in docstrings and `$...$` in MyST and Markdown.
- Keep one symbol per object and one term per concept across pages.
- Keep "natural parameters", $\Sigma$ and the mappings $\theta$ to `theta`, $\eta$ to `eta`, $\psi$ to `log_partition`.
- Label only equations you reference. Use `:label:` and `{eq}` for those equations.
- Support numerical claims with values, sources, tolerances and the relevant benchmark environment.

## Gotchas

Docstrings reach the public site through Sphinx. Preserve NumPy sections, quoted output, error messages and code identifiers.
Compare the rewrite with the original. Revert any change in mathematical meaning.
Read the result once for leftover filler or a shift in tone.
Apply the [STE-style pass](references/ste.md) last, within its scope. Follow its checker and reporting instructions.
