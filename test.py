import requests
import json

GEMINI_API_KEY = "AIzaSyCg7EYEU6bVGJ2sVCIzT7CYlV7GlpjG0M8"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

prompt_text = "Explain how AI works in a few words"

headers = {
    "Content-Type": "application/json",
    "X-goog-api-key": GEMINI_API_KEY
}

payload = {
    "contents": [
        {
            "parts": [
                {"text": prompt_text}
            ]
        }
    ]
}

response = requests.post(GEMINI_API_URL, headers=headers, json=payload, timeout=15)
print("Status code:", response.status_code)
data = response.json()
print(json.dumps(data, indent=2))

results = data.get("results")
if results:
    print("Response text:", results[0]["contents"][0]["parts"][0]["text"])
else:
    print("No results in response")
