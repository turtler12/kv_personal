"""One-time converters of the legacy artifacts behind the plots of record into the new durable tree (SPEC section
10; deleted after sign-off). Entry: ``kvt migrate plan|apply|verify`` (:func:`~kvt.migrate.driver.plan` / ``apply`` / ``verify``) (:mod:`kvt.migrate.cli`).

* :mod:`~kvt.migrate.legacy` reads the old formats (no old-code imports); :mod:`~kvt.migrate.spec` loads the manifest
  ``legacy.toml`` (what to migrate, where it lives, the spot-check numbers);
* :mod:`~kvt.migrate.maps` (read-only legacy maps + LEGACY.md), :mod:`~kvt.migrate.answers`,
  :mod:`~kvt.migrate.stats` (GLM moments), :mod:`~kvt.migrate.results`, :mod:`~kvt.migrate.controls` convert one
  artifact kind each;
* :mod:`~kvt.migrate.driver` walks manifest + configs (plan / apply / verify, reports, digest map).
"""
