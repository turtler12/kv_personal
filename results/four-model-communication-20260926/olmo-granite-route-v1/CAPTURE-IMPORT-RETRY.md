# Additive capture preflight recovery

The first immutable payload (config17c4a448, manifest1ccff037, archive89458fb5) was installed at `/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/code-v1`. Its actual remote CPU preflight failed while importing `transfer_runtime.py`, which imports `mesh_architectures` by its ordinary module name. The capture driver had loaded helpers under aliases without exposing their verified installation directory to sibling imports. No GPU job was launched.

Preserve that installation and the local `uploaded-preflight-failure-v1` evidence. The corrected payload and run use the additive remote root `/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/capture-import-retry-v1`. The only execution changes are helper import bootstrap and this artifact destination. Verify actual helper imports with CUDA uninitialized, the 20 historical cache stat bindings, exact runtime versions, and new immutable payload hashes before launch.

PLAN.md, data, candidate order, accepted fit lineage, models, controls, all resource/time/storage limits, and scientific gates remain exactly frozen. This recovery creates no new experiment hypothesis or quality claim. Failed preflight artifacts are not overwritten.
