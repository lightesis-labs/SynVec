# syntax=docker/dockerfile:1
# Máy chủ SynVec trên Linux: dựng lõi SynBit rồi chạy.
#   docker compose up -d                 (khoá quản trị in ra một lần: docker compose logs synvec)
#   có card NVIDIA: docker compose -f compose.yaml -f compose.gpu.yaml up -d
# Dùng mã SynBit có sẵn trên máy thay vì tải từ GitHub: docker build --build-context synbit=<thư mục SynBit> .
FROM scratch AS synbit
ARG SYNBIT_REPO=https://github.com/lightesis-labs/SynBit.git#main
ADD ${SYNBIT_REPO} /

FROM rust:1-bookworm AS core
WORKDIR /src
COPY --from=synbit rust rust
RUN cargo build --release --locked --lib --manifest-path rust/Cargo.toml
# Đoạn quét trên CPU của SynVec (AVX2 chọn lúc chạy, máy khác dùng vòng lặp thường).
COPY synvec/native/scan.rs .
RUN rustc --edition 2021 --crate-type cdylib --crate-name synvec_scan -C opt-level=3 -C panic=abort \
    -C strip=symbols scan.rs -o libsynvec_scan.so

# Debian, not Alpine: the NVIDIA driver needs glibc.
FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir numpy
COPY --from=core /src/rust/target/release/libsynbit_core.so /opt/synbit/lib/
COPY --from=synbit synbit /opt/synbit/python/synbit
COPY synvec /opt/synvec/synvec
COPY --from=core /src/libsynvec_scan.so /opt/synvec/synvec/native/
ENV SYNBIT_CORE_LIBRARY=/opt/synbit/lib/libsynbit_core.so \
    PYTHONPATH=/opt/synbit/python:/opt/synvec \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --no-create-home synvec && mkdir /data && chown synvec /data
USER synvec
VOLUME /data
EXPOSE 7700
# Lần chạy đầu tạo cấu hình và khoá quản trị trong /data.
CMD ["sh", "-c", "{ [ -f /data/cfg.json ] || python -m synvec init --config /data/cfg.json --host 0.0.0.0; } && exec python -m synvec serve --config /data/cfg.json"]
