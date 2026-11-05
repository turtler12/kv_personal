# kvt: cross-model KV-cache transfer

A small SOURCE model prefills a prompt, a learned map turns its KV cache into a big RECEIVER's cache, and the receiver
answers without prefilling the context itself.

* `STARTUP.md`: what it is and how to try it in ten minutes.
* `docs/QWEN38_DOCKER_CUSTOMER_GUIDE.md`: customer setup and operating guide for the Qwen3.8-27B Docker workflow.
* `CLAUDE.md`: rules and how to drive runs (also for agents).
* `docs/RUN.md`: pipelines, pods, status, plots. `docs/CANONICAL_RECIPE.md`: the recipe and its decision log.
* `kvt/` code, `configs/` experiments, `tests/` CPU tests, `final_plots/` headline plots, `reports/` history.
