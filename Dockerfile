# Base images pinned by digest, so a rebuild months later uses exactly the same Python and uv
FROM python:3.11.15-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3

COPY --from=ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b /uv /uvx /bin/
# Lambda Web Adapter: passes the requests of AWS Lambda to uvicorn. Only Lambda starts it (from /opt/extensions); anywhere else the file
# is not used. The two AWS_LWA variables below tell it the port and the path that shows that the service is ready
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0@sha256:17cfd08eff1dfea3f6a9a1e9c65fdac80aa4919b6085e746615530f43f57d2f1 /lambda-adapter /opt/extensions/lambda-adapter

ENV PATH="/code/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    MODEL_PATH=/code/models/model.bin \
    AWS_LWA_PORT=9696 \
    AWS_LWA_READINESS_CHECK_PATH=/health

WORKDIR /code

# Dependencies first, in their own layer: rebuilt only when pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

# Then the package itself and the trained models
COPY src/ src/
COPY models/ models/
RUN uv sync --locked --no-dev

# The service only reads files, so it does not need the rights of root
RUN useradd --system app
USER app

EXPOSE 9696
ENTRYPOINT ["uvicorn", "jobshop_surrogate.predict:app", "--host", "0.0.0.0", "--port", "9696"]
