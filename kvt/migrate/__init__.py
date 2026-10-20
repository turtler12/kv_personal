"""One-time converters + verifiers of the legacy artifacts behind the plots of record into the new durable tree
(deleted after sign-off; PLAN phase 6). Entry: ``kvt migrate plan|apply|verify|gate`` (:mod:`kvt.migrate.cli`).

* :mod:`~kvt.migrate.legacy` reads the old formats (no old-code imports); :mod:`~kvt.migrate.spec` loads the manifest
  ``legacy.toml`` (what to migrate, where it lives);
* :mod:`~kvt.migrate.maps`, :mod:`~kvt.migrate.answers`, :mod:`~kvt.migrate.stats`, :mod:`~kvt.migrate.results`,
  :mod:`~kvt.migrate.controls` convert one artifact kind each;
* :mod:`~kvt.migrate.driver` walks manifest + configs (plan / apply / verify, reports, digest map);
* :mod:`~kvt.migrate.gate` + ``legacy_collect.py`` (old-side script, run by the old venv) = the bitwise plot gate.
"""
