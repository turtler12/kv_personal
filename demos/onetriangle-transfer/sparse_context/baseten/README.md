# Baseten custom-server handoff

Copy `config.yaml.template` to a Truss deployment's `config.yaml`, replace the
registry image placeholder with a published immutable digest, and configure
registry credentials through the customer's Baseten secret mechanism when
needed. The image remains private unless its owner deliberately publishes it.
The pinned model snapshots are provisioned through Baseten's `weights` mounts;
this feature is currently marked Preview. Confirm access and `H100:2` capacity
with the customer's account. No registry push or Baseten deployment was made
when creating this template.

The template runs the complete custom server on two GPUs. The source selects
context and the target performs native prefill/generation. It does not connect
to an existing Baseten-managed decoder or an existing enterprise model API.

`--trust-provider-ingress` explicitly relies on Baseten's authenticated private
ingress. Do not use it on a publicly reachable server without an authenticated
proxy. Direct Docker runs retain the default requirement for
`ONETRIANGLE_API_KEY` when binding beyond loopback.

After a successful deployment, send the same JSON shown in the parent README
to Baseten's production `/predict` URL with
`Authorization: Bearer $BASETEN_API_KEY`. Baseten maps it to this server's
`/v1/chat/completions`. The custom route is also exposed through the
deployment's `/sync/v1/chat/completions` path. Use the actual deployment URL
returned by Baseten; none has been created here.

Before releasing to customer traffic, validate model mounts, startup memory,
health, same-case native/optimized answer quality and full HTTP latency on the
deployed hardware. The local image benchmark does not establish provider
performance, throughput or billing savings.

Official references checked October 10, 2026:

- https://docs.baseten.co/development/model/custom-server
- https://docs.baseten.co/reference/truss-configuration
- https://docs.baseten.co/inference/calling-your-model
