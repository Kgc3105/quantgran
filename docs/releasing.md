# Releasing QuantGran

Publish approved versions from a verified version tag using the existing trusted publisher.
Keep the PyPI environment restricted to explicitly approved tags. Mark release candidates
as prereleases on GitHub and include the exact version in the pip installation command.
Verify the wheel and source distribution, attach both with SHA-256 checksums to the
GitHub release and test the public links.

## Before the first upload

1. Check that the project name is available. Verify that the Apache-2.0 license ships in both distributions. Add the final repository URL under `[project.urls]` in `pyproject.toml` once known.
2. Create the public GitHub repository, review the files and push the default branch. Keep credentials, model files, local caches and unpublished data outside Git.
3. Create GitHub environments named `testpypi` and `pypi`. Restrict deployments to version tags and configure required reviewers where available. Protect creation of release tags.
4. Configure [pending Trusted Publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for `quantgran` in [TestPyPI](https://test.pypi.org/manage/account/publishing/) and [PyPI](https://pypi.org/manage/account/publishing/). Enter the repository owner, repository name, workflow filename `release.yml` and the corresponding environment. For an existing project, add a publisher in its settings. The workflow needs no stored upload token.

## For each release

Use a clean checkout. Update `quantgran/_version.py` and `CHANGELOG.md`. Build both distributions and inspect their contents.

Follow the [Python compatibility policy](api.md). Review changes to
`tests/api_v1.py` against the last release. Keep the historical fixtures
and verify their digests with the installed wheel. Run the client type
check from outside the checkout with `python -m mypy --strict path/to/tests/typecheck_api.py`.
Review any new required inputs or removed fields before tagging.

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
python -m pip install dist/quantgran-0.1.0-py3-none-any.whl
python -m unittest discover -s tests -v
quantgran --demo --max-relative-mse 0.01 --html demo.html
```

Replace the example version below and in the wheel path for later releases. Review the installed-wheel CI results on Python 3.11, 3.12 and 3.13. Create the tag at the reviewed commit and use GitHub CLI to start the manual workflow.

```sh
git tag -a v0.1.0 -m "QuantGran 0.1.0"
git push origin v0.1.0
gh workflow run release.yml --ref v0.1.0 -f destination=testpypi
```

Check the TestPyPI page after the workflow succeeds. From a new virtual environment outside the checkout, install dependencies from PyPI first.

```sh
python -m pip install torch safetensors numpy
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps quantgran==0.1.0
quantgran --version
quantgran --demo --json demo.json --html demo.html
```

After reviewing the test upload, run `gh workflow run release.yml --ref v0.1.0 -f destination=pypi` from the repository. This rebuilds from the same tag. Verify `python -m pip install quantgran==0.1.0` in another fresh environment and create a GitHub release from the tag with the changelog. PyPI file names cannot be reused. Fix published artifacts by releasing a new version.
