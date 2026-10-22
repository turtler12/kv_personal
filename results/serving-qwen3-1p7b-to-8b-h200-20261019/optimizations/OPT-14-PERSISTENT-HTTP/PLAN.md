# OPT-14: persistent HTTP transport

Status: **PROMOTED**, with nginx upstream keepalive **ROLLED BACK**

## Hypothesis

Allowing clients and the managed proxy to reuse HTTP/1.1 connections can remove
connection setup overhead without changing model execution or outputs.

## Candidate

- Frame non-streaming JSON with `Content-Length` and leave HTTP/1.1 connections
  persistent.
- Frame streaming SSE with HTTP chunked transfer encoding and a terminating
  zero-length chunk.
- Emit each SSE chunk as one atomic buffered write.
- Set `TCP_NODELAY` on accepted server sockets so small streaming chunks are not
  delayed by Nagle/delayed-ACK interaction.

Separately canary nginx upstream keepalive. Treat it as an independent proxy
configuration change and roll it back unless public ABBA improves.

## Gate

Require exact JSON and SSE responses, ten consecutive JSON requests and ten
consecutive streaming requests on the same socket, preserved API error behavior,
and successful public API acceptance. Promote the origin transport on correctness
and local transport evidence. Do not claim a public TTFT win unless repeated
managed-proxy measurements improve. Do not retain nginx upstream keepalive if the
public ABBA regresses.
