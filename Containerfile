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
    python3 \
    python3-pip \
    libGL \
    glib2 \
    curl \
    && pip3 install --no-cache-dir --no-deps mediapipe==1.5.0 \
    && pip3 install --no-cache-dir numpy absl-py flatbuffers certifi opencv-python-headless matplotlib \
    && mkdir -p /usr/local/share/waytuber/models /usr/local/libexec \
    && curl -fsSL "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" \
       -o /usr/local/share/waytuber/face_landmarker.task \
    && curl -fsSL "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" \
       -o /usr/local/share/waytuber/pose_landmarker_lite.task \
    && curl -fsSL "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" \
       -o /usr/local/share/waytuber/hand_landmarker.task \
    && dnf clean all

ENV MPLCONFIGDIR=/tmp/matplotlib

COPY --from=builder /src/target/release/waytuberd /usr/local/bin/waytuberd
COPY --from=builder /src/target/release/waytuber /usr/local/bin/waytuber
COPY assets/Seed-san.vrm /usr/local/share/waytuber/models/Seed-san.vrm
COPY scripts/waytuber-face-tracker.py /usr/local/libexec/waytuber-face-tracker
RUN chmod 0755 /usr/local/libexec/waytuber-face-tracker

ENTRYPOINT ["/usr/local/bin/waytuberd"]
