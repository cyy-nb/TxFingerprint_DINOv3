# Example: Contract Validation Only

## User request

```text
只校验我提供的 result.json，告诉我哪项没通过。
```

Record the exact input path as user supplied. Plan one `contracts` step and use
the existing result validator. The run root holds the validator log and evidence
files. The validator needs no experiment outputs of its own.

## Draft example

Replace both copies of `inputs/result.json` with the file supplied by the user.
Set a new `execution.run_root` before building the plan. Save this draft JSON
outside that new run root so it stays empty until the plan is created.

```json
{
  "request": "只校验我提供的 result.json，告诉我哪项没通过。",
  "selected_functions": ["contracts"],
  "inputs": {
    "result": {
      "path": "inputs/result.json",
      "source": "user",
      "contract_status": "not_checked",
      "readable": true
    }
  },
  "execution": {
    "preset": "smoke",
    "run_root": "output/agent_validation_example",
    "fresh_waveforms": true,
    "overwrite": false,
    "model_mode": "not_applicable"
  },
  "dependencies": [
    {
      "step_id": "validate_result",
      "function": "contracts",
      "reason": "The user requested validation of one result file.",
      "depends_on": [],
      "command": [
        "conda", "run", "-n", "txfp_dinov3", "python",
        "skills/rf-fingerprint-contracts/scripts/validate.py", "result", "inputs/result.json"
      ],
      "expected_artifacts": []
    }
  ]
}
```

## Failure example

If the real validator returns an error for a missing metric, report the
condition, fingerprint and field identified in the log. Set the checklist status to
`incomplete`, record the observed exit code and failed contract on the single
row, and preserve the input file.
