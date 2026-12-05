# Upload instructions

The package has two different destinations:

1. `repository/`: the actual Git repository (code, data and results).
2. `release_assets/`: 180 binary fitted checkpoints and optional reading/export archives.

Keep both directories locally. Extract the repository ZIP before uploading; do not add that ZIP or the outer package to Git.

## Prepare repository metadata

Create an empty GitHub repository, for example `rivanet-reproducibility`. Fill your real author information in `CITATION.cff` and `AUTHORS.md`. From inside the local `repository/` directory run:

```bash
python scripts/configure_repository.py --url https://github.com/OWNER/REPOSITORY
python scripts/refresh_manifest.py
python scripts/verify_package.py
```

Replace OWNER/REPOSITORY with the actual account and repository name. Sign in to GitHub Desktop or Git using your account.

## Publish repository files

For this number of files, use GitHub Desktop or Git rather than repeatedly dragging files into the browser. A Git CLI sequence, after replacing the remote URL, is:

```bash
git init
git branch -M main
git add .
git commit -m "Release RIVA-Net reproducibility package v1.0.0"
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

The prepared `.gitignore` excludes downloaded raw images, checkpoints, generated outputs and caches. The checkpoint files are outside this repository. Do not move `release_assets/` inside it.

## Publish fitted checkpoints as Release assets

Create a release with tag **v1.0.0**, using `RELEASE_NOTES.md` as the description. Attach the files from `release_assets/` to that release. These are assets, not Git commits. Each checkpoint asset is smaller than 1.1 GB, while the complete set is about 58.99 GB.

If you use the GitHub CLI, create the release yourself and then optionally run:

```powershell
gh release create v1.0.0 --repo OWNER/REPOSITORY --title "RIVA-Net reproducibility v1.0.0" --notes-file RELEASE_NOTES.md
.\scripts\upload_release_assets.ps1 -Repository OWNER/REPOSITORY -AssetsDirectory "..\release_assets"
```

The uploader verifies every checkpoint hash before upload and stops on an error. It does not overwrite an already existing asset. If a connection fails, inspect which files reached the release before retrying. After upload, test a small download first:

```bash
python scripts/fetch_checkpoints.py --model RIVA-Net --fold 0 --seed 42
```

Link to the original data record for the raw images and annotations.

## Freeze the paper link

Use the public repository URL and the fixed release tag in the paper. Optionally archive that release with Zenodo and add the **new software-release DOI** using `configure_repository.py --archive-doi DOI`. Keep the software DOI separate from the original dataset DOI. Refresh the manifest after intentional changes.

Use `docs/DATA_AND_CODE_AVAILABILITY.txt` only after the repository and promised release assets are publicly accessible. 

## Verified GitHub guidance

GitHub's normal Git limit is 100 MiB per file; browser uploads have a 25 MiB per-file limit. Large research binaries can be distributed through releases or Git LFS. This package uses Release assets to avoid putting 58.99 GB into Git history. Check the current asset allowance for your plan before upload. Sources: [GitHub large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github), [Release documentation](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
