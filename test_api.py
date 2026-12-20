from google import genai

client = genai.Client()  # automatically reads GEMINI_API_KEY
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Say hello in 5 words or fewer.",
)
print(response.text)
