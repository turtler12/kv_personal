# Authorized experiments host cleanup

User explicitly requested complete experiment removal on68.209.74.213 and six otherhosts, excluding209.20.157.40. The exact path allowlist is experiments-cleanup-manifest.json.

Stop customservices and stale watcher; preserve providerJupyter route on7000; unmount externalNFS and comment exactfstab line; delete allowlisted local experiment data without traversing mounts or directorysymlinks; remove unusedvLLMimage; reset emptyMIG configuration to fullGPUs. Verify no compute/customservices or listedpaths, dfusage, baselineaccess.

No backup requested; deletion is intentional. Local reports remain. Sharedvolumedata and protectedhost untouched.
