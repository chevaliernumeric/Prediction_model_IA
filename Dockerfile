# Application image (Python 3.12). Debian slim rather than Alpine: pyarrow
# (needed by Streamlit) and later LightGBM ship no musl wheels.

# --- Build stage: install dependencies into a virtualenv ---------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# INSTALL_DEV=1 (default, development and tests): pytest and ruff included.
# INSTALL_DEV=0 (production, compose.prod.yaml): runtime dependencies only.
ARG INSTALL_DEV=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /build
# Only pyproject.toml first: dependency layer is rebuilt only when it changes.
# constraints.txt pins the versions checked in use, so every machine gets the same.
COPY pyproject.toml constraints.txt ./
RUN INSTALL_DEV=$INSTALL_DEV python -c "import os, tomllib; \
p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
dev = p['optional-dependencies']['dev'] if os.environ['INSTALL_DEV'] == '1' else []; \
print('\n'.join(p['dependencies'] + dev))" > requirements.txt \
    && pip install -r requirements.txt -c constraints.txt

# --- Runtime stage ------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH

# pg_dump / pg_restore 18 (same major version as the postgres:18 server) for
# the daily backup (jobs/backup.py), from the official PostgreSQL apt repository.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && install -d /usr/share/postgresql-common/pgdg \
    && curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
        https://www.postgresql.org/media/keys/ACCC4CF8.asc \
    && . /etc/os-release \
    && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt ${VERSION_CODENAME}-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-client-18 \
    && apt-get purge -y curl && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app . .
# Mount points of the volumes (data, logs, reports), owned by the app user.
RUN mkdir -p data logs reports && chown app:app data logs reports

USER app

CMD ["python", "-m", "pytest"]
