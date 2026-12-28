FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m analyst && chown analyst /app
USER analyst
EXPOSE 8000
CMD ["sh","-c","python pipeline.py && exec python -m uvicorn app:app --host 0.0.0.0"]
