---
name: show-me
description: >-
  Explain a design, algorithm, derivation or code change visually.
  Use for show-me requests, diagrams, sketches or comparisons that need a page.
  Skip durable documentation and plots already covered by matplotlib.
---

# Show me

Choose the smallest view that answers the question. Keep the explanation next to the visual.
Follow the delivery instructions for [Codex](../../../dev-notes/agent-hosts/codex.md#visual-delivery) or [Cursor](../../../dev-notes/agent-hosts/cursor.md#visual-delivery).

## View hierarchy

| Question | Start with |
|---|---|
| What does the algorithm do? | Short pseudocode |
| What runs when? | A call tree such as `fit → e_step → posterior_gig` |
| Where does each responsibility live? | A shallow file tree with labels |
| How do components interact? | A diagram supported by the current client |
| What changed? | A diff of the existing view |
| How do the formulas relate? | LaTeX, with KaTeX in HTML for dense comparisons |
| What do the data show? | A PNG from `normix.utils.plotting` with golden-ratio sizing and `dpi=110` |

## Delivering an HTML artifact

Use one focused page when a simpler view cannot carry the comparison.
Start with the [HTML template](references/html-template.html) and [worked example](references/specimen.html).
Keep the project colors, real labels and data. Apply [STE-style](../unslop/references/ste.md) to captions and labels.
Check desktop and mobile layouts. Inline dependencies when the user requests offline delivery.

Keep conversation artifacts outside the git tree. Never commit a conversation report.
Promote durable content to `docs/` or `dev-notes/` only when appropriate. Publishing requires separate authorization.

Done when the user can read the view in the reply or open the delivered artifact.
