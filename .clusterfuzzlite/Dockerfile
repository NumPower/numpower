# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#fuzzing
# References: ClusterFuzzLite documentation, "Build integration" (Dockerfile and build.sh); OSS-Fuzz
#             documentation, "Setting up a new project" (base-builder image); Docker documentation
#
# Build image of the fuzz targets, used by the ClusterFuzzLite actions and by the local helper.
#
# The base image is pinned by digest: the digest below is the multi-platform index of the
# base-builder tag latest as resolved on 2026-12-17 (linux/amd64 manifest
# sha256:66c00a2ce711a4bda8a177f3acb45150c827ee5468fb07db01d3d053331ac811, linux/arm64 manifest
# sha256:75b9fbeb92d690c9669940626f179151fe3366e47a7f61bd7eb0e21ded8436df). To move to a newer
# image, resolve the digest of the tag again and change only the line below.
#
# The base image already provides clang, zip and a CMake that is new enough; CMake and Ninja are
# installed from the distribution so the build does not depend on what the image happens to carry.
FROM gcr.io/oss-fuzz-base/base-builder@sha256:c9e3165c493e0b43fafd90a46597f518b9f3c62834337e2ba77419c4531c553b

RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY . $SRC/numpower
WORKDIR $SRC/numpower
COPY .clusterfuzzlite/build.sh $SRC/
