import logging
from fastapi import FastAPI, Request
from .summarizer import summarize_url

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

@app.post("/api/summarize")
async def api_summarize(request: Request):
    data = await request.json()

    groq_api_key = data.get("groq_api_key", "")

    url = data.get("url","")

    model_choice = data.get("model_choice", "gemma2-9b-it")

    length_choice = data.get("length_choice", "medium")

    output_lang = data.get("output_lang", "English")

    logger.info(f"Recieved summarization request for URL: {url}")
    result = await summarize_url(groq_api_key, url, model_choice, length_choice, output_lang)

    return {"result":result}