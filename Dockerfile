# syntax=docker/dockerfile:1
# Everything for a phone on Linux x86-64: dm2q-emu, hostlinkd and the browser viewer, with Mesa's Lavapipe to render without a GPU.
# No firmware is inside; mount your own boot inputs at /firmware. docker-compose.yml does that.
#   docker build --platform linux/amd64 -t dm2q-emu .
FROM --platform=linux/amd64 ubuntu:24.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        clang cmake ninja-build pkg-config python3-minimal libpython3-stdlib \
        libvulkan-dev libshaderc-dev liblz4-dev libpng-dev \
        libavcodec-dev libavutil-dev libswscale-dev \
        mesa-vulkan-drivers && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src src
COPY tests tests
COPY tools/linux tools/linux
RUN cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ && \
    cmake --build /build --target dm2q-emu --parallel "$(nproc)" && \
    strip --strip-debug -o /dm2q-emu /build/dm2q-emu

# docker build --target test .
FROM builder AS test
COPY tools tools
RUN cmake --build /build --parallel "$(nproc)" && ctest --test-dir /build -j "$(nproc)" --output-on-failure

# Both halves of hostlinkd: the host's for this image, and the guest's to copy into a phone that you have root on.
FROM --platform=linux/amd64 golang:1.24-bookworm AS hostlinkd
ENV CGO_ENABLED=0 GOTOOLCHAIN=local
WORKDIR /src
COPY tools/hostlinkd/go.mod tools/hostlinkd/go.sum ./
RUN go mod download
COPY tools/hostlinkd/ ./
RUN GOARCH=amd64 go build -trimpath -ldflags='-s -w -buildid=' -o /out/hostlinkd-dm2q . && \
    GOARCH=arm64 go build -tags hl_dm2q_guest -trimpath -ldflags='-s -w -buildid=' -o /out/hostlinkd-dm2q-guest .

FROM --platform=linux/amd64 ubuntu:24.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive
# mesa-vulkan-drivers has Lavapipe, which needs no GPU, and the drivers for /dev/dri.
RUN apt-get update && apt-get install -y --no-install-recommends \
        mesa-vulkan-drivers libvulkan1 libshaderc1 liblz4-1 libpng16-16t64 \
        libavcodec60 libavutil58 libswscale7 \
        adb python3-minimal libpython3-stdlib socat tini && \
    rm -rf /var/lib/apt/lists/*
# Your own user and group, so that the files in ./exchange belong to you. The emulator refuses a shader cache below a directory that
# others can write to, so /data belongs to this user alone.
ARG DM2Q_UID=1000 DM2Q_GID=1000
RUN install -d -m 755 -o "$DM2Q_UID" -g "$DM2Q_GID" /data /exchange && install -d /firmware
COPY --from=builder /dm2q-emu /usr/local/bin/dm2q-emu
COPY --from=hostlinkd /out/hostlinkd-dm2q /usr/local/bin/
COPY --from=hostlinkd /out/hostlinkd-dm2q-guest /opt/dm2q/hostlinkd/
COPY tools/hostlinkd/LICENSE /opt/dm2q/hostlinkd/
COPY LICENSE tools/viewer/viewer.py tools/macos/aosp-keybox.xml /opt/dm2q/
# What makes the ready snapshot (tools/setup-linux.sh); they need only Python's standard library.
COPY tools/bootstrap-hostlinkd.py tools/extract-kernel-offsets.py tools/build-hostlink-sepolicy.py /opt/dm2q/tools/
COPY tools/dm2q-ctl.py tools/docker/entrypoint.sh /usr/local/bin/
ENV DM2Q_RUN_DIR=/data/run HOME=/data PYTHONUNBUFFERED=1
USER $DM2Q_UID:$DM2Q_GID
VOLUME /data
EXPOSE 8080 7555 25555 25556
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
