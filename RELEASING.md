# Releasing datavyn

Publication is manual and runs from `.github/workflows/publish.yml`. It uses PyPI Trusted Publishing (OpenID Connect), so no API token or password is stored in GitHub or in this repository.

## One-time setup

1. **Create the GitHub repository** `manasvi-0/datavyn` and push `main` to it. The project URLs in `pyproject.toml` already point there.
2. **Create two GitHub environments** under Settings > Environments:
   - `testpypi`
   - `pypi`
   Add yourself as a required reviewer on `pypi`. Restrict both to the `main` branch.
3. **Register a pending trusted publisher on TestPyPI** at `https://test.pypi.org/manage/account/publishing/`:
   - PyPI project name: `datavyn`
   - Owner: `manasvi-0`
   - Repository: `datavyn`
   - Workflow filename: `publish.yml`
   - Environment name: `testpypi`
4. **Repeat on PyPI** at `https://pypi.org/manage/account/publishing/`, with environment name `pypi`.

A pending publisher lets the first upload create the project. Do not create the project by hand and do not create an API token.

## Before each release

1. Update `version` in `pyproject.toml`, and the matching heading in `CHANGELOG.md`. A version can never be re-uploaded, so bump it after any failed attempt that reached an index.
2. Run the offline suite locally: `.venv/bin/python -B -m unittest discover -s tests`.
3. Check the package name is still free on both indexes (the workflow does this too):
   - `https://pypi.org/pypi/datavyn/json`
   - `https://test.pypi.org/pypi/datavyn/json`
   A 404 means the name is free. Before the first upload, that is expected.
4. Confirm `scripts/feed_db.py` and other local data are not staged: `git status --short`.

## Publish

1. Go to Actions > **Publish** > **Run workflow** on `main`.
2. Choose the target:
   - `testpypi` to rehearse. Keep `expect_new_project` on for the first run.
   - `pypi` for production. Type the exact version (for example `0.1.0`) in `confirm_version`. A wrong or empty value stops the run before anything is uploaded.
3. The jobs run in this order:
   - **preflight**: checks the version, the confirmation, and the package name on the chosen index.
   - **test**: runs the offline suite.
   - **build**: builds the sdist and wheel with uv, refuses files that contain data, `.env` or the destructive database script, and runs `twine check --strict`.
   - **smoke**: installs the wheel into an empty environment and runs `datavyn --help` and an import.
   - **publish-testpypi** or **publish-pypi**: uploads with Trusted Publishing. Only the selected publish job runs. Only publish jobs have `id-token: write`.
4. For `pypi`, approve the `pypi` environment when GitHub asks.

## Verify after upload

Do these in a fresh environment, not the development one.

```bash
# TestPyPI (dependencies come from PyPI)
python3.14 -m venv /tmp/dv-check && . /tmp/dv-check/bin/activate
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ "datavyn==0.1.0"
datavyn --help
python -c "import datavyn; print(datavyn.__all__)"
```

For PyPI, drop the `--index-url` and `--extra-index-url` options and install `datavyn==0.1.0` from PyPI.

Also check:
- The project page shows version 0.1.0, the MIT license, the Alpha classifier, and the repository links.
- The release shows a provenance attestation (PyPI "Provenance" section), produced by the trusted publisher.
- `pip download datavyn==0.1.0 --no-deps` followed by the sdist's own tests, if you want to re-run the offline suite on the published sdist.

## If something goes wrong

- **Upload rejected because the version exists:** versions cannot be replaced. Bump the version and publish again.
- **Preflight says the name exists:** check the owner on the project page. Do not proceed unless it is your project.
- **Trusted publisher error:** the workflow file name, repository, or environment name must match the pending publisher exactly.
- **A bad release reached PyPI:** yank it on the project's Manage page so new installs skip it. Yanking does not delete the files. Publish a fixed version.
