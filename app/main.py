from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from .auth import COOKIE_NAME, SESSION_SECONDS, authenticate, init_users, make_token, user_from_request
from .config import APP_NAME, LLM_WARMUP, REPORT_DIR, UPLOAD_DIR
from .db import counts, get_analysis, init_db, list_rpds, recent_analyses, replace_chunks, save_analysis, upsert_rpd
from .mcp_client import MCPClient
from .services.admin_ingest import AdminUploadError, add_pdf_to_reference
from .services.embeddings import EmbeddingError, check_embeddings
from .services.ingest import ingest_pdf, text_to_chunks
from .services.llm_service import LLMService
from .services.pdf_service import annotate_pdf
from .services.plagiarism import analyze_pdf
from .services.rag_service import create_rag
from .services.reference_db import reference_info
from .services.university_client import UniversityClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app = FastAPI(title=APP_NAME)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

rag_service = create_rag()  # поиск сразу по двум базам: загруженные РПД (app.db) + эталонная SQLite
llm_service = LLMService()
mcp_client = MCPClient()


def _safe_filename(filename: str | None) -> str:
    name = Path(filename or "rpd.pdf").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Разрешены только PDF-файлы.")
    return name


def _save_upload(upload: UploadFile) -> Path:
    filename = _safe_filename(upload.filename)
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}_{filename}"
    with target.open("wb") as out:
        shutil.copyfileobj(upload.file, out)
    return target


async def _background_init() -> None:
    """При старте: проверить, что индекс эталонной базы готов, затем прогреть LLM."""
    rag_service.reload(force=True)
    if rag_service.reference.mode != "numpy":
        logger.warning(
            "Индекс эталонной SQLite-базы не готов (режим: %s). Проверка работать не будет. "
            "Постройте индекс: python scripts/build_reference_index.py",
            rag_service.reference.mode,
        )
    else:
        logger.info("Индекс эталонной базы готов: %s", rag_service.reference.status())
    if LLM_WARMUP:
        await llm_service.warmup()


@app.on_event("startup")
async def startup() -> None:
    init_db()
    init_users()  # создаёт таблицу users и учётные записи admin / user
    app.state.init_task = asyncio.create_task(_background_init())

# =========================================================
# АВТОРИЗАЦИЯ И РОЛИ
# =========================================================

ADMIN_ALLOWED_API = {"/api/ollama-status", "/api/mcp-status"}  # служебные адреса, доступные админу


def _is_admin_path(path: str) -> bool:
    return path == "/admin" or path.startswith("/admin/")


def _is_api_path(path: str) -> bool:
    return path.startswith("/api/") or path == "/admin/upload"


def _home_for(user: dict) -> str:
    return "/admin" if user["role"] == "admin" else "/"


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Пускает на страницы только вошедших и разводит роли: админ видит /admin, пользователь всё остальное."""
    path = request.url.path
    if path.startswith("/static") or path == "/health":
        return await call_next(request)

    user = user_from_request(request)
    request.state.user = user

    if path == "/login":
        return await call_next(request)

    if user is None:
        if _is_api_path(path):
            return JSONResponse({"ok": False, "error": "Нужно войти в систему."}, status_code=401)
        return RedirectResponse("/login", status_code=303)

    if path == "/logout":
        return await call_next(request)

    if user["role"] == "admin":
        allowed = _is_admin_path(path) or path in ADMIN_ALLOWED_API
    else:
        allowed = not _is_admin_path(path)

    if not allowed:
        if _is_api_path(path):
            return JSONResponse({"ok": False, "error": "Недостаточно прав."}, status_code=403)
        return RedirectResponse(_home_for(user), status_code=303)

    return await call_next(request)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    user = request.state.user
    if user:
        return RedirectResponse(_home_for(user), status_code=303)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"app_name": APP_NAME, "error": None, "login": ""},
    )


@app.post("/login")
async def login_submit(request: Request, login: str = Form(""), password: str = Form("")):
    login = login.strip()
    error = None
    status_code = 200
    user = None

    if not login or not password:
        error, status_code = "Введите логин и пароль.", 400
    else:
        user = await run_in_threadpool(authenticate, login, password)
        if user is None:
            error, status_code = "Неверный логин или пароль.", 401

    if user is None:
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"app_name": APP_NAME, "error": error, "login": login},
            status_code=status_code,
        )

    response = RedirectResponse(_home_for(user), status_code=303)
    response.set_cookie(
        COOKIE_NAME,
        make_token(user["login"]),
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return response


@app.post("/logout")
async def logout():
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE_NAME)
    return response


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={
            "app_name": APP_NAME,
            "rag_status": rag_service.status(),
            "reference": reference_info(),
        },
    )


@app.post("/admin/upload")
async def admin_upload(file: UploadFile = File(...)):
    """Добавляет РПД в эталонную базу. Файл не проверяется на антиплагиат и не попадает в app.db."""
    try:
        filename = _safe_filename(file.filename)
    except HTTPException as exc:
        return JSONResponse({"ok": False, "error": exc.detail}, status_code=400)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)
        result = await run_in_threadpool(add_pdf_to_reference, tmp_path, filename, rag_service)
        return {"ok": True, **result}
    except AdminUploadError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=422)
    except EmbeddingError as exc:
        return JSONResponse({"ok": False, "error": f"Не удалось проиндексировать файл: {exc}"}, status_code=503)
    except Exception as exc:
        logger.exception("Ошибка при добавлении РПД в эталонную базу")
        return JSONResponse(
            {"ok": False, "error": f"Ошибка загрузки файла, он не был добавлен в базу: {exc}"},
            status_code=500,
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_name": APP_NAME,
            "stats": counts(),
            "recent": recent_analyses(6),
            "rpds": list_rpds(8),
            "rag_status": rag_service.status(),
            "reference": reference_info(),
            "llm_status": llm_service.last_status,
        },
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "app": APP_NAME, "rag": rag_service.status()}


@app.get("/api/mcp-status")
async def mcp_status() -> JSONResponse:
    try:
        tools = await mcp_client.list_tools()
        return JSONResponse({"ok": True, "tools": tools})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)


@app.get("/api/ollama-status")
async def ollama_status() -> JSONResponse:
    embeddings = await check_embeddings()
    llm = await llm_service.check()
    ok = bool(embeddings.get("ok") and llm.get("ok"))
    return JSONResponse(
        {"ok": ok, "embeddings": embeddings, "llm": llm, "rag": rag_service.status()},
        status_code=200 if ok else 503,
    )


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):
    pdf_path = _save_upload(file)
    try:
        result = await analyze_pdf(
            pdf_path,
            rag_service,
            llm_service=llm_service,
            mcp_searcher=mcp_client,
        )

        annotated_path = REPORT_DIR / f"{uuid.uuid4().hex}_highlighted.pdf"
        await run_in_threadpool(annotate_pdf, pdf_path, annotated_path, result["matches"])

        analysis_id = save_analysis(
            filename=Path(file.filename or "rpd.pdf").name,
            originality=result["originality"],
            total_words=result["total_words"],
            matched_words=result["matched_words"],
            result=result,
            original_pdf_path=pdf_path,
            annotated_pdf_path=annotated_path,
            mcp_used=result["mcp_used"],
        )

        report_payload = {**result, "analysis_id": analysis_id, "filename": file.filename}
        (REPORT_DIR / f"{analysis_id}.json").write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        
        return RedirectResponse(url=f"/reports/{analysis_id}", status_code=303)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ошибка проверки PDF")
        raise HTTPException(status_code=500, detail=f"Не удалось проверить PDF: {exc}") from exc


@app.get("/reports/{analysis_id}", response_class=HTMLResponse)
async def report_page(request: Request, analysis_id: int):
    row = get_analysis(analysis_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Отчёт не найден")
    result = json.loads(row["result_json"])
    return templates.TemplateResponse(
        request=request,
        name="report.html",
        context={
            "app_name": APP_NAME,
            "row": row,
            "result": result,
        },
    )


@app.get("/reports/{analysis_id}/pdf")
async def report_pdf(analysis_id: int):
    row = get_analysis(analysis_id)
    if row is None or not row["annotated_pdf_path"]:
        raise HTTPException(status_code=404, detail="PDF отчёта не найден")
    path = Path(row["annotated_pdf_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Файл отсутствует на диске")
    return FileResponse(path, media_type="application/pdf", filename=f"rpd_report_{analysis_id}.pdf")


@app.get("/reports/{analysis_id}/json")
async def report_json(analysis_id: int):
    row = get_analysis(analysis_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Отчёт не найден")
    result = json.loads(row["result_json"])
    return JSONResponse(
        {
            "analysis_id": analysis_id,
            "filename": row["filename"],
            **result,
        }
    )


@app.post("/api/reindex")
async def reindex(full: bool = True):
    try:
        result = await run_in_threadpool(rag_service.rebuild, full)
        return {"ok": True, **result}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/sync")
async def sync_university():
    try:
        response = await run_in_threadpool(UniversityClient().fetch_rpd)
        saved = 0
        for item in response.rpd:
            rpd_id = upsert_rpd(
                item.university_rpd_id,
                item.discipline_id,
                item.title,
                source="university_api",
            )
            replace_chunks(rpd_id, text_to_chunks(item.text))
            saved += 1

        if saved:
            await run_in_threadpool(rag_service.rebuild)
        return {"ok": True, "saved": saved, "rag": rag_service.status()}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)