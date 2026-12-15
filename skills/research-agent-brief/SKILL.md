---
name: research-agent-brief
description: Turn a vague research-automation request into a precise, evidence-driven agent specification before implementation. Use when the user wants an agent built around an experiment, a harness, or a repeatable scientific workflow.
metadata:
  short-description: Define a research agent before building it
---

# Research Agent Brief

Use this skill before implementation when the user asks for an agent around an
experiment but the decision logic, information sources, or acceptance evidence
are still implicit.

## Non-negotiable sequence

1. Do not execute or edit files on the first turn.
2. Restate the user's goal and problem in your own words.
3. Separate known facts from assumptions.
4. Ask exactly one question per turn.
5. Use the answer to decide the next single highest-value question.
6. Do not write the specification until the decision policy, information sources,
   and objective evidence are explicit.

## What each question must uncover

Ask in this order, skipping only what the user has already made explicit:

1. What scientific or engineering problem is being solved?
2. What decision does the agent make at each step, and what must it never decide?
3. Which first-hand sources does it read: code, config, data, logs, metrics,
   papers, or human confirmation?
4. What counts as objective success or failure?
5. What artifacts prove the result, and who may interpret scientific meaning?
6. Which harness executes the agent, and which existing skills or tools must be
   reused?
7. What is the smallest end-to-end closure, from input to final deliverable?
8. What may run automatically, and what requires confirmation?

One question means one question sentence. A compact set of answer choices belongs
to the same question only when it removes ambiguity rather than adding a second
decision.

## If the request is vague

First supply 8-12 professional terms that experts in the field actually use.
Then rewrite the requirement with those terms. Do not use jargon merely to sound
technical; use it to expose missing decisions and artifact boundaries.

For example, an RF experiment may require terms such as waveform synthesis,
channel-impairment modeling, IQ dataset, sample contract, leakage control,
representation learning, detection protocol, evaluation matrix, evidence chain,
workflow orchestration, reproducibility, and acceptance gate.

## Go deeper, not merely broader

Identify what a top specialist would inspect without being asked:

- the primary code path and canonical configuration;
- data provenance, split boundaries, and leakage checks;
- the exact evaluation protocol and frozen thresholds;
- the strongest trivial baseline or shortcut explanation;
- failure modes that can make a plausible result invalid;
- the smallest experiment that can falsify the claim;
- the artifact hashes, logs, and contract checks that make the claim auditable.

Prefer first-hand evidence over summaries. Do not confuse a successful command, a
generated chart, or an existing checkpoint with a validated result.

## Required output specification

When the interview is complete, produce:

1. **Goal and boundary**: what the agent does and explicitly does not decide.
2. **Harness and skill routing**: when to use the whole workflow versus one skill.
3. **Fixed DAG**: ordered stages, dependencies, and failure stops.
4. **Information contract**: exact inputs, paths, schemas, and source of truth.
5. **Execution profile**: defaults, expensive modes, confirmation gates, and
   overwrite rules.
6. **Evidence contract**: commands, exit codes, artifacts, hashes, logs, and
   objective acceptance gates.
7. **Scientific boundary**: what the agent may certify and what remains a human
   judgment.
8. **Reusable skill**: a standalone `SKILL.md` with trigger conditions, workflow,
   outputs, and verification steps.

## Evidence standard

Never report "completed" without inspectable evidence. At minimum, require:

- exit code 0 for every planned step;
- every expected artifact exists and is readable;
- applicable schema or contract checks exit 0;
- logs identify the command, time, and failure point;
- final claims distinguish engineering success from scientific interpretation.

If a check cannot be run, state that it is unverified and why. Do not replace
missing evidence with confidence or prose.
