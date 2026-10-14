# Wrap a tested runtime image with its process-fixed model profile.
ARG BASE_IMAGE=onetriangle-prefill:models-20261010
FROM ${BASE_IMAGE}
ARG PROFILE
ENV ONETRIANGLE_MODEL_PROFILE=${PROFILE}
