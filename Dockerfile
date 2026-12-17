# medmemory 运行镜像：把 wheel 装进可复现的 Python 运行时。
# 默认不启动常驻服务，只做导入自检；需要 REST / MCP 时由 docker run 显式给出命令。
# 构建前先在本地产出 wheel：python -m build

FROM python:3.12-slim

# wheel 由构建上下文提供；一次装齐 REST（api）与 MCP（mcp）所需依赖。
COPY dist/*.whl /tmp/wheels/
RUN set -- /tmp/wheels/*.whl \
    && pip install --no-cache-dir "${1}[api,mcp]" \
    && rm -rf /tmp/wheels

# REST（FastAPI/uvicorn）监听端口；MCP 走 stdio，不占用端口。
EXPOSE 8000

WORKDIR /app
RUN chown 10001:10001 /app
USER 10001:10001

# 默认只打印版本，不跑服务：
#   REST：docker run --rm -p 8000:8000 medmemory:0.1.0 python -m medmemory.api
#   MCP ：docker run --rm -i medmemory:0.1.0 medmemory-mcp
CMD ["python", "-c", "import medmemory; print('medmemory', medmemory.__version__)"]
