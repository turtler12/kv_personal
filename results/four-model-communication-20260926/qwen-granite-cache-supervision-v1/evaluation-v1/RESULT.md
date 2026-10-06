# Qwen3 → Granite: cache supervision was not supported

The fixed comparison is complete and independently accepted. Adding `0.02 × normalized cache MSE` to the KL objective did not meet either predeclared improvement gate. The experiment remains a valid negative result; it does not qualify a route.

Both arms began at the same accepted 2,496-update endpoint and received 960 matched updates over the same TRAIN schedule. Evaluation used 64 article-disjoint held-out cases, with 32 in each approximate prefix-length bucket and 64 scored continuation tokens per case. Both candidates passed the physical source-use controls and native-reference parity checks.

At approximately 256 prefix tokens, mean KL was **0.547886** for pure KL and **0.548746** for KL plus cache MSE. Treatment won **13/32** paired cases. At approximately 512 tokens, mean KL was **0.724814** and **0.728343**, with treatment winning **15/32**. Lower KL is better. The required mean KL improvement was at least 0.10 and the required win count was at least 20/32 in each bucket; neither passed.

Mean continuation NLL above native was **0.136151 → 0.137523** at 256 tokens and **0.310409 → 0.314852** at 512. Both arms failed the absolute KL and NLL-gap references of 0.02. These are distribution and likelihood metrics, not answer-accuracy percentages.

Training completed 1,920 combined updates in about **32 minutes**. Evaluation completed 128 candidate rows in about **4.6 minutes**, on the GH200. These durations describe this finished contrast; they are not an estimate for completing the four-model research program. **0/48 required routes are qualified.**

![Accepted fixed comparison](comparison-v1.png)

Evidence: `comparison-v1.json` SHA-256 `6c1cd2e5e5faac61d64ecee5a8cbdd08d661edc45f4f5b513db715501d88332b`; independent comparison review `8ed6e8244cd0adcd9934c1673b050397107c96349df1d0070fdef770bf14dadb`; evaluation acceptance `d95bccff0627664a08b1625d2d9b8031f47c2f19db1044ffe9555c24618bc4d6`.

This contrast is closed. Its DEV outcomes will not be reused as fresh validation, and no coefficient, seed, or checkpoint sweep is implied. All generated tensors are now historical; collection and hashing must not be repeated. The prospective direct Qwen-to-Granite layer diagnostic is a separate representation test over previously exposed TRAIN articles.
