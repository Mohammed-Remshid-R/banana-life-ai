FROM python:3.11-slim


ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=10000


WORKDIR /app


# Node.js + system libraries required by the ML stack
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        nodejs \
        npm \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        && rm -rf /var/lib/apt/lists/*


# Make "python" available inside Linux/Docker
RUN ln -s /usr/local/bin/python3 /usr/local/bin/python


# Python dependencies
COPY requirements.txt .


RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# Copy application
COPY . .


# Backend dependencies
WORKDIR /app/backend


RUN npm install


# Build React frontend
WORKDIR /app/frontend


RUN npm install && \
    npm run build


# Start from project root
WORKDIR /app


EXPOSE 10000


CMD ["node", "backend/server.js"]
