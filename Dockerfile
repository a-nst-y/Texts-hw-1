# Базовый образ
FROM python:3.11-slim

# Не буферизовать вывод Python
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Рабочая директория
WORKDIR /app

# Установим зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код и базу алиасов
COPY main.py ./main.py
COPY law_aliases.json ./law_aliases.json

# Открываем порт приложения
EXPOSE 8978

# Запуск Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8978"]

