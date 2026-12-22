FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN useradd --system --uid 10001 lab
USER lab
EXPOSE 8000
CMD ["python","server.py","--host","0.0.0.0","--port","8000"]
