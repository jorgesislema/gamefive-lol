# Submission checklist

**Do not treat this file as complete until the owner opens every page below and marks it.** Local
tests and repository text cannot substitute for human deployment, publication, legal, or media
review.

- [ ] Public GitHub repository contains the reviewed source and is accessible without signing in.
- [ ] MIT license is visible in the repository About/metadata panel.
- [ ] Streamlit Community Cloud demo is deployed, accessible, and uses synthetic data by default.
- [ ] YouTube demo video is uploaded and shorter than 3 minutes.
- [x] New public docs are written in English; Spanish translation is beneath each English video scene.
- [x] README links directly to `docs/AI_SHOWCASE.md`.
- [ ] `.junie/` guidance is included in the published file list; `.idea/` is included only after a
  person confirms it contains no local or private files.
- [x] Current `git ls-files` and `git log --all --name-only` contain no GRID/raw-data files (both
  were empty in this checkout; recheck after staging and before publishing).
- [ ] Data terms are reviewed and any required written GRID/OE decision is recorded before
  publishing restricted derived results.
- [x] Riot Games disclaimer is present in `README.md`, `DATA_NOTICE.md`, and the app footer.
- [ ] GitHub Actions has run on the published commit and is green; the badge must show that run.
- [ ] Owner has added genuine PyCharm/Junie screenshots to `docs/screenshots/`.
- [ ] Owner has selected a real OE candidate from local `reports/candidate_game5_series.csv` for
  the opening scene and reviewed data terms before using it.
- [ ] Owner has reviewed and approved all text, figures, app behavior, and video claims.

## Current observed status

The GitHub repository page is public but reports **“This repository is empty.”** This local
checkout currently has no tracked files or Git history. No commit, push, cloud deployment, YouTube
upload, or human IDE screenshot has been made. The CI badge in README is configured but has not
been shown green on the remote.