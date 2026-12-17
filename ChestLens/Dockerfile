FROM node:22-bookworm-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
COPY public/ /build/public/
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/app PORT=7860
RUN useradd -m -u 1000 app && apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 && pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY backend/ ./backend/
COPY artifacts/model.pt ./artifacts/model.pt
COPY --from=frontend /build/frontend/dist ./frontend/dist
USER app
EXPOSE 7860
CMD ["sh","-c","exec python -m uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
