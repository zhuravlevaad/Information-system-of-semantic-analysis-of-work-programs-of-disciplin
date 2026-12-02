from __future__ import annotations

from fastapi import FastAPI
import uvicorn

app = FastAPI(title="Mock University RPD API")

DATA = {
    "rpd": [
        {
            "university_rpd_id": "PORTAL-RPD-201",
            "discipline_id": "WEB-01",
            "title": "Веб-разработка",
            "text": "Цель дисциплины — сформировать навыки разработки клиент-серверных веб-приложений. Изучаются HTTP, HTML, CSS, JavaScript, архитектура веб-приложения и работа с API. Практические занятия посвящены созданию небольшого прикладного веб-сервиса и его тестированию.",
        },
        {
            "university_rpd_id": "PORTAL-RPD-202",
            "discipline_id": "ИНФ-02",
            "title": "Информационные системы",
            "text": "Дисциплина формирует представление о жизненном цикле информационных систем, моделировании данных и взаимодействии прикладных компонентов. Практика включает анализ требований, разработку структуры базы данных и подготовку программных интерфейсов для обмена информацией.",
        },
    ]
}


@app.get("/api/rpd")
def get_rpd():
    return DATA


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=3100)
