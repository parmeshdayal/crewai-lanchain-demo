

import google.generativeai as genai
genai.configure(api_key="AIzaSyCRfZD-Ep857Xqbnlx175gIE5Rh-5RiX1E")

model = genai.GenerativeModel("gemini-1.5-flash")

def ask_gemini(prompt: str) -> str:
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return "Sorry, something went wrong with the Gemini API."