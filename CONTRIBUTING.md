# Contributing

The project is open source under the MIT license. A useful contribution is small, tested, and explains the behavior it changes.

## Before coding

Open an issue if the change touches the score, the API, or the data format. For a typo or a missing test, a pull request is enough.

## Prepare the branch

1. Fork the repository, or create a branch if you already have access.
2. Start from `main`.
3. Install the environment described in [docs/development.md](docs/development.md).

## Check

Run the light suite before opening the pull request:

```bash
python -m pytest tests/test_domain_layer.py tests/test_engine_contract.py tests/test_cloud_storage.py tests/test_training_config.py tests/test_manifests.py tests/test_quality_gate.py tests/test_external_code_safety_scan.py tests/test_external_knowledge_intake.py tests/test_coach_live_summary.py tests/test_evaluate_lipsync.py -q
```

If you change the dashboard or the evaluation, also run the tests for the file you touched.

## The pull request

- One subject per pull request.
- Describe the behavior before and after.
- Do not add a key, a corpus, or model weights.
- The domain stays independent of Flask and Supabase.

## Code of conduct

The [code of conduct](CODE_OF_CONDUCT.md) applies to issues, pull requests, and discussions.
