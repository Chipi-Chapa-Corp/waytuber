FROM registry.fedoraproject.org/fedora:44 AS builder

RUN dnf -y install \
    cargo \
    rust \
    clang \
    clang-devel \
    gcc \
    pkg-config \
    pipewire-devel \
    dbus-devel \
    && dnf clean all

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release --locked --bin waytuberd --bin waytuber

FROM registry.fedoraproject.org/fedora:44 AS runtime

RUN dnf -y install \
    pipewire-libs \
    mesa-vulkan-drivers \
    vulkan-loader \
    dbus-libs \
    && dnf clean all

COPY --from=builder /src/target/release/waytuberd /usr/local/bin/waytuberd
COPY --from=builder /src/target/release/waytuber /usr/local/bin/waytuber

ENTRYPOINT ["/usr/local/bin/waytuberd"]
