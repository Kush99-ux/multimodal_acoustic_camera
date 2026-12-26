# Public release checklist

Use this checklist before publishing or mirroring the repository. It is a review procedure, not permission to change protected source or historical evidence.

## Sensitive and provenance-bearing material

Review tracked files, untracked files intended for release, Git history, release archives, and external documentation for:

- Known: `scratch/`, `reference_original/` and earlier commits contain private camera addresses (see [data management](data_management.md)).
- Private LAN addresses, stream endpoints, credentials, and machine-specific absolute paths.
- `config/local_settings.py`, environment files, logs, and local hardware configuration.
- Scratch scripts, diagnostic captures, screenshots, historical JSON/CSV, and generated reports that may embed paths, endpoint metadata, device details, or operator information.
- Model weights and configuration: identify source, version, checksum where available, and license/redistribution terms.
- Third-party package, vendor manual, hardware diagram, and dataset licenses and attribution requirements.
- Experimental artifacts whose conditions, data provenance, limitations, or evidence class are not clear from the accompanying text.

Private network values can expose device endpoints and internal topology. Absolute workstation paths can reveal usernames and directory layouts. Hardware configuration can disclose private device details or falsely suggest a verified setup. Historical outputs can carry all of these as metadata even when the narrative is sanitized.

## Preserve originals and prepare release copies

1. Keep each original script, capture, result, report, and protected reference unchanged as the provenance record.
2. If release review requires redaction, create a separately named copy in a reviewed release area; never overwrite or silently edit the original.
3. Document redacted fields and rationale, then verify that values, units, sample counts, and scientific meaning were not changed.
4. Keep an access-controlled mapping between the copy and original if the mapping contains sensitive paths or identifiers.
5. Have a second reviewer inspect the copy, metadata, and diff before publication.

If a committed-history exposure requires remediation, handle it as a separate, explicitly authorized Git-history operation with a preservation and coordination plan. Do not treat editing the current working tree as removal from existing commits, and do not rewrite history as part of routine documentation cleanup.

Do not casually edit `demo/core/runner.py`, `reference_original/`, the experiment database, or historical research outputs. They carry implementation or experimental provenance and have explicit protection requirements. Any needed cleanup requires separate authorization and a preservation plan.

## Final manual checks

- Confirm ignored local configuration, database sidecars, captures, logs, and runtime outputs are not accidentally added to a release. Ignore rules do not untrack files already tracked by Git.
- Search the final release contents and history for secrets, personal data, endpoints, and absolute paths; record the scan's scope rather than claiming a complete audit without one.
- Confirm intended camera and audio hardware status, current configuration, and known calibration limitations are stated accurately.
- Confirm every metric is labelled synthetic, historical, user-reported, software-validated, hardware-validated, or unverified as appropriate.
- Confirm model-weight provenance and all third-party and vendor terms before redistribution.
- Verify documentation links, setup commands, supported dependency claims, and CI scope.
- Confirm protected reference material, database files, and originals are not included in any redaction/export workflow unless separately authorized.
