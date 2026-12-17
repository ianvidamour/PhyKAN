---
name: delegate-work
description: Delegate batches of routine tasks and focused first-pass reviews to sub-agents with bounded scope and verifiable results.
---

# Delegate work

## Choose the first pass

- Delegate one batch of routine, independently checkable work to one sub-agent. Good fits include mapping callers across files, comparing sweep configurations, and carrying out an agreed mechanical edit with a quick verification check.
- Delegate a focused, read-only first pass when a diff, set of scripts, or logs requires substantial reading. Use one sub-agent by default. Request another pass only for a distinct question or a consequential gap in coverage. For full standards and spec reviews, follow the applicable code-review workflow.
- Handle quick lookups, isolated edits, and known test commands directly. Keep tightly coupled work and final decisions about scientific methods or interpretation with the main agent. If sub-agents are unavailable, do the work directly.

## Brief the sub-agent

- Start with fresh context. Give the agent the question, acceptance criteria, exact files or revision and baseline, and any applicable local instructions. Pass paths and relevant constraints in place of full chat history, long logs, or copied diffs.
- Use a lightweight model or lower reasoning effort for routine work when available. Use enough reasoning for the review question, especially when tracing numerical behaviour or scientific assumptions. Keep delegation one level deep.
- Make reviews read-only. For agreed edits, name the writable files, the behaviour to preserve, and the verification check. Assign one writer per file and honour any staging or approval required by the applicable workflow.
- Ask for a compact report with findings and file or line references, checks and outcomes, and any gaps or assumptions. For edits, also ask for the files changed. Include raw output only when it is needed to substantiate a finding.

## Verify and finish

Check material findings against the cited evidence and inspect delegated edits and their checks before reporting completion. Investigate the specific gaps or conflicting evidence that could change the result. The main agent owns the final answer and reports material uncertainty.

When evaluating the pilot, compare similar direct and delegated tasks using total parent and sub-agent usage, including retries, when available. Also compare review coverage and rework. Treat shorter main-agent context as a separate benefit.
