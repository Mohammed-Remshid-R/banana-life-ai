# ================================
# Banana Life AI - Hugging Face
# ================================


FROM python:3.11-slim


# Prevent Python from creating .pyc files
# and ensure logs appear immediately
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1


# Hugging Face Spaces expects the application
# to listen on port 7860
ENV PORT=7860


WORKDIR /app


# --------------------------------
# System dependencies
# --------------------------------


RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        nodejs \
        npm \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        && rm -rf /var/lib/apt/lists/*


# --------------------------------
# Python dependencies
# --------------------------------


COPY requirements.txt .


RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# --------------------------------
# Copy project
# --------------------------------


COPY . .


# --------------------------------
# Install backend dependencies
# --------------------------------


WORKDIR /app/backend


RUN npm install


# --------------------------------
# Build React frontend
# --------------------------------


WORKDIR /app/frontend


RUN npm install && \
    npm run build


# --------------------------------
# Start application
# --------------------------------


WORKDIR /app


EXPOSE 7860


CMD ["node", "backend/server.js"]
