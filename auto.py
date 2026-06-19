import asyncio
import json
import httpx
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

async def fetch_tsn_content(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        response = await client.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        article_body = soup.find('div', class_='c-article__body') or soup.find('div', class_='e-content')
        
        if article_body:
            return article_body.get_text(strip=True)
        else:
            return soup.get_text(strip=True)

async def process_data_with_gemini(raw_text, api_key):
    client = genai.Client(api_key=api_key)
    
    config = types.GenerateContentConfig(
        system_instruction="Ти — експерт з автоматизації даних. Зроби стислий рерайт тексту українською мовою. "
                           "Поверни відповідь виключно у форматі JSON із ключами 'title' (короткий заголовок) та 'summary' (суть новини в 2-3 реченнях).",
        response_mime_type="application/json"
    )
    
    response = await asyncio.to_thread(
        client.models.generate_content,
        model='gemini-2.0-flash',
        contents=raw_text,
        config=config
    )
    
    structured_data = json.loads(response.text)
    return structured_data

async def main():
    gemini_key = ""
    
    url = "https://tsn.ua/politika/ukrayina-ta-ssha-obhovoriuiut-plan-zamorozuvannia-viyny-the-economist-3109766.html"
    
    try:
        print("Збираємо статтю з ТСН...")
        text = await fetch_tsn_content(url)
        
        text_preview = text[:1000] if len(text) > 1000 else text
        
        print("Відправляємо текст в Gemini API для аналізу...")
        result_json = await process_data_with_gemini(text_preview, gemini_key)
        
        print("\n--- Автоматизація успішна! Результат від ШІ ---")
        print(f"Заголовок: {result_json['title']}\n")
        print(f"Короткий зміст: {result_json['summary']}")
        print("------------------------------------------------")
        
    except Exception as e:
        print(f"Помилка в процесі автоматизації: {e}")

if __name__ == "__main__":
    import sys
    import io
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    
    asyncio.run(main())