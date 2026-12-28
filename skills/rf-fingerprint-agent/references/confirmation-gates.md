# Confirmation Gates

Show the resolved plan before asking for confirmation. Include the actual
arguments, input and output paths, estimated cost, model source, and any
files the run can replace.

## Automatic smoke execution

An ordinary smoke task may execute after:

- required inputs pass contract validation;
- a new run root is allocated;
- no custom profile or overwrite is present;
- the planned function set is unambiguous.

## Mandatory confirmation

Pause and wait for explicit confirmation before:

1. `formal` or a high-cost detector run;
2. custom transmitter impairment/profile values;
3. any `use_formal_3000` evaluation, including an explicit request for it;
4. `--force`, overwrite, or a destination containing existing artifacts;
5. reusing a run root or resuming a run root with existing state;
6. a profile change, including synthesis with a custom Rician K list. Show the
   exact K values in dB, the channel conditions used downstream, and model source.

## Confirmation content

Show:

```text
preset / scene count / modulation / conditions
selected inputs and validation status
detector model source and checkpoint behavior
run root and output destinations
exact operations that may consume GPU, disk, or overwrite files
expected artifacts and stop conditions
```

Wait for an explicit reply to the displayed configuration. Ask again when the
operation, inputs, destinations, or costs change materially. For fresh signal
generation, allocate a new run root even when a user authorizes reuse of a
different stage's destination.
