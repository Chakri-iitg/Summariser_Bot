import logging
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from googletrans import Translator
import validators
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from pytube import YouTube
from langchain_yt_dlp.youtube_loader import YoutubeLoaderDL
from langchain.schema import Document
logger = logging.getLogger(__name__)

translator = Translator()

MAP_PROMPT_TEMPLATE = PromptTemplate(
    template = "Summarize the following text concisely:\n\n{text}\n\nCONCISE SUMMARY:",
    input_variables=["text"]
)

COMBINE_PROMPT_FORMAT = {
    "short": "Given the following summaries, consolidate them into a single, comprehensive summary in {output_lang}. "
             "The final should be under 100 words:\n\n{{text}}\n\nFINAL SUMMARY:",
    "medium": "Given the following summaries, consolidate them into a single, comprehensive summary in {output_lang}. "
             "The final should be under 300 words:\n\n{{text}}\n\nFINAL SUMMARY:",
    "long": "Given the following summaries, consolidate them into a single, comprehensive summary in {output_lang}. "
             "The final should be under 500+ words:\n\n{{text}}\n\nFINAL SUMMARY:",
}


# def _truncate_docs(docs, max_chars=12000):
#     """
#     Combine docs but keep total size under max_chars to avoid token limit error.
#     Returns a list of documents (truncated if needed).
#     """
#     logger.info("Truncking")
#     output = []
#     total = 0
#     logger.info(f"{docs}")
#     for d in docs:
#         doclen = len(d.page_content)
#         # logger.info(f"{doclen,max_chars}")
#         if total + doclen > max_chars:
#             break
#         output.append(d)
#         total += doclen 
    
#     return output

from langchain.schema import Document

def split_long_paragraph_into_docs(doc, max_chars=3000):
    text = doc.page_content
    # Split text every max_chars
    return [
        Document(page_content=text[i:i+max_chars])
        for i in range(0, len(text), max_chars)
    ]

def process_docs_for_token_limit(docs, max_chars=3000):
    processed = []
    for d in docs:
        if len(d.page_content) > max_chars:
            # Split and extend
            processed.extend(split_long_paragraph_into_docs(d, max_chars))
        else:
            processed.append(d)
    return processed

async def summarize_url(groq_api_key, url, model_choice, length_choice, output_lang):

    if not groq_api_key.strip() or not url.strip():
        return {'summary':"Please provide both the Groq API key and a valid URL"}
    
    if not validators.url(url):
        return {'summary':"Invalid URL provided."}

    try:

        logger.info(f"Summarizing URL: {url} with model: {model_choice}, length: {length_choice}, lang: {output_lang}")
        
        llm = ChatGroq(model = model_choice, groq_api_key = groq_api_key)

        is_youtube_url = "youtube.com" in url.lower() or "youtu.be" in url.lower()

        if is_youtube_url:

           
            loader = YoutubeLoaderDL.from_youtube_url(url, add_video_info=True)
            # # docs = loader.load()
            try:
            #     docs1 = loader.load()[0].metadata['description']
            #     docs = Document(page_content=docs1)
            #     logger.info(f"{docs.page_content}")
            # except Exception as e:
            #     return {'summary' : "Error occured while loading.."}
            # logger.info(f"{docs}")

            # return {'summary':f"{docs}"}
           
                docs = YouTubeTranscriptApi.get_transcript(url)
                logger.info(f"Transcript done")
            except Exception as e:
                return {'summary':"Failed fetching the transcript"}
           
        else:

            loader = UnstructuredURLLoader(
                urls = [url], 
                ssl_verify= True, 
                headers={"User-Agent":"Mozilla/5.0"}
                )
            docs = loader.load()
        logger.info("Truncating the docs")

        # truncated_docs = _truncate_docs(docs, max_chars=12000)
        truncated_docs = process_docs_for_token_limit(docs, max_chars=3000)

        logger.info("Truncation done.")

        if not truncated_docs:
            return {"summary": "Input text is too large, please try with a shorter video or webpage."}
        
        
        combine_template_string = COMBINE_PROMPT_FORMAT[length_choice].format(output_lang=output_lang)

        combine_prompt_template = PromptTemplate(template=combine_template_string, input_variables=["text"])

        chain = load_summarize_chain(
            llm,
            chain_type = "map_reduce",
            map_prompt = MAP_PROMPT_TEMPLATE,
            combine_prompt = combine_prompt_template
        )
        logger.info("Summarize Chain created")
        summary = chain.run(truncated_docs)

        if output_lang.lower() != "english":
            translated = translator.translate(summary, dest = output_lang.lower())

            return {"summary": f"**Summary (translated to {output_lang.capitalize})**:\n\n" + translated.text}
        else:
            logger.info(f"Returning the summary: {summary}")
            return {"summary":  summary}
        
    except Exception as e:

        logger.exception("Error in Summarizaition")
        return {"summary": f"Exception occured: {e}"}