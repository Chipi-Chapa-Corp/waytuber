FROM registry.fedoraproject.org/fedora:44 AS builder

RUN dnf -y install \
    cargo \
    rust \
    clang \
    clang-devel \
    gcc \
    gcc-c++ \
    pkg-config \
    pipewire-devel \
    dbus-devel \
    && dnf clean all

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --bin waytuberd --bin waytuber \
    && mkdir -p /out-libs \
    && for f in /src/target/release/libonnxruntime* /src/target/release/libwebgpu*; do \
         [ -e "$f" ] && cp -L "$f" /out-libs/; \
       done \
    && ls -lh /out-libs

FROM registry.fedoraproject.org/fedora:44 AS runtime

RUN dnf -y install \
    pipewire-libs \
    mesa-vulkan-drivers \
    vulkan-loader \
    dbus-libs \
    libstdc++ \
    libgomp \
    libGL \
    glib2 \
    && mkdir -p /usr/local/share/waytuber/models /usr/local/lib \
    && dnf clean all

COPY --from=builder /src/target/release/waytuberd /usr/local/bin/waytuberd
COPY --from=builder /src/target/release/waytuber /usr/local/bin/waytuber
COPY --from=builder /out-libs/ /usr/lib64/
COPY assets/Seed-san.vrm /usr/local/share/waytuber/models/Seed-san.vrm
RUN ldconfig

ENTRYPOINT ["/usr/local/bin/waytuberd"]
