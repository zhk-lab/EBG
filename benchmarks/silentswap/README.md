# SilentSwap construction

SilentSwap introduces five semantic substitutions per DeNovoSWE repository.
Construction verifies changed behavior while retaining the original tests,
then records the locations and intended behavior differences.

Use Linux/WSL, a dedicated Python environment, Git, curl, and Docker. The builder
downloads `denovoswe_public.jsonl` from
[DeNovoSWE](https://huggingface.co/datasets/AweAI-Team/DeNovoSWE/tree/main).
Copy [.env.example](.env.example) to `benchmarks/silentswap/.env`, fill in the key,
and export it in Bash before running from the repository root:

```bash
python -m pip install -r benchmarks/silentswap/requirements.txt
set -a
. benchmarks/silentswap/.env
set +a
python benchmarks/silentswap/scripts/build_formal_samples.py --resume
python benchmarks/silentswap/scripts/build_batch_samples.py --count 100 --resume
python benchmarks/silentswap/scripts/expand_multi_swaps.py
```

These commands can call a model and run containers. Inspect `--help` before
construction. The formal builder creates seed samples; the batch builder fills
the collection; expansion adds and validates multiple substitutions. Default
outputs are the ignored `benchmarks/silentswap/data/` and `.work/` directories.
The expansion script uses this layout and expects 100 samples. For an initial
check, run only the formal builder (three seed samples). The builder fixes the
model and endpoint defaults documented in `.env.example`.

## Data and validation

Use the [released dataset](../dataset_card.md) for evaluation. Its Gold
annotations retain the original `gold_source` and `adjudication_status`
fields. The original annotation process covered all 100 tasks, with a
second reviewer assigned to a stratified subset of 25 tasks and disagreements
resolved by adjudication. The builder generates draft annotations.

To check the native construction directory, run:

```bash
python benchmarks/silentswap/scripts/validate_dataset.py
```

The validator checks sample layout, repository changes, Gold fields, code
locations, and verification evidence. Add `--release-ready` to reject pending,
rejected, or model-only annotations. Validation uses the sample files alone.

`code_locations.py` contains shared patch and symbol-location helpers. Paper
prediction and judges are maintained separately in the repository root.

Run `python -m pytest benchmarks/silentswap/tests -q`. Full dataset checks skip
when constructed data is absent; Docker-dependent tests require Docker.
