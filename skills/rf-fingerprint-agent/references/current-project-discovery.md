# Current-Project Artifact Discovery

Automatic discovery is deliberately narrow. It prevents a result from another
experiment or project from silently entering the current task.

## Scope

The scope root is the active checkout for the current project. When invoking
installed skills outside the repository, set `RFFI_PROJECT_ROOT` to this
checkout. Resolve candidate paths before following them. Search only the
current checkout, including its configured output locations.

## Candidate order

1. Use the path the user supplied for this request, subject to the applicable
   input checks. An explicit path is a user selection.
2. For an omitted path, consider the current conversation's already selected
   artifacts within the current project.
3. Look for compatible, readable outputs in completed run manifests and other
   verified artifacts under the current project's configured output root.

Prefer the newest completed candidate only after validation. A newer file that
fails validation is not a valid fallback.

## Artifact matching

| Requested input | Candidate | Required check |
| --- | --- | --- |
| dataset | `dataset.h5` | `validate.py dataset <path>` exits 0 |
| token cache | condition cache directory | `validate.py cache <path> --condition <condition>` exits 0 |
| model | compatible checkpoint for the requested condition | stage loader's checkpoint compatibility checks |
| detection result | `result/*.json` | `validate.py result <path>` exits 0 |
| report | validated result plus a writable new output directory | result contract and destination check |

Record the selected path, source, source run if available, readability, and
contract status in `request_plan.json`. Record validator commands and observed
results in the run manifest and checklist. If an applicable check is still
pending for an explicit input, place that check before its first use.

## Missing or ambiguous candidates

If no candidate passes, ask one question about the missing input. For a request
that explicitly limits execution to one function, ask for the necessary input
path and keep the function set fixed. For broader requests, the user can choose
to add the upstream function. When compatible verified candidates differ in a
material parameter, ask which one to use.

## Safety checks

- Resolve paths before use.
- Reject automatic candidates whose resolved path leaves the current project.
- Do not use a planned, draft, running, or failed run as an automatic input.
- Do not overwrite an existing artifact. Allocate a new run root unless the
  user explicitly confirms reuse or overwrite.
