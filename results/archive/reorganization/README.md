# Reorganization record

The results tree was grouped into reports, experiments, validation, and archive.
No original files were missing after relocation. Native inference records,
judging inputs and judgments, and compressed archives kept their original bytes.

- `moves.json`: former top-level entries and their current locations.
- `original-file-sha256.json`: hashes taken before relocation.
- `historical-path-aliases.json`: dated and shortened historical folder names.
- `verification.json`: file accounting, changed derived files, and validation results.
- `edited-originals/`: original copies of changed report/build files. Generated
  Python caches and browser-test status files may change without retained copies.

Collection-time manifests and compressed archives remain original snapshots.
Their historical paths are resolved by `../../../scripts/result_paths.py`; changed derived
reports are accounted for in `verification.json`.

Python source copies were subsequently moved to `../../../scripts/`; see
`code-relocation.json` for their destinations. The earlier verification record
describes the layout before that code relocation.
