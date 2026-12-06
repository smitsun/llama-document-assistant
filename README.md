# Llama Document Assistant

A Flask app for asking questions about uploaded PDFs and text files. It ranks passages with TF-IDF and streams Llama's answers.

## Run locally

Create a git-ignored `.env` with your provider's OpenAI-compatible endpoint, key, and model.

~~~dotenv
LLAMA_API_KEY=your_api_key_here
LLAMA_BASE_URL=https://your-provider.example/v1
LLAMA_MODEL=your_provider_model_name
~~~

~~~sh
python -m pip install -r requirements.txt
python app_web.py
~~~

Open [localhost:5000](http://localhost:5000) and upload a TXT or text-based PDF. Scanned PDFs need OCR first.

`rag_helper.py` handles document retrieval. The command-line examples in `app.py` and `app_doc.py` also require `colorama`.
