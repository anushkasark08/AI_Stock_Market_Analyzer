r"""
chatbot_demo.py - Non-interactive chatbot demo for screenshots.
Run with: .\venv\Scripts\python.exe chatbot_demo.py

Simulates a full chatbot session and prints real responses.
"""
import os
import sys
os.environ["MPLBACKEND"] = "Agg"  # no pop-up windows
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatbot.ai_prediction_chatbot import AIPredictionChatbot

sep = "=" * 60

print(sep)
print("AI PREDICTION CHATBOT - Demo Session")
print(sep)
print()
print("Commands: price <TICKER>  |  plot <TICKER>  |  recommend  |  help  |  exit")
print()

bot = AIPredictionChatbot()

queries = [
    "price AAPL",
    "price MSFT",
    "price TSLA",
    "recommend",
    "help",
]

for q in queries:
    print(f"Ask: {q}")
    result = bot.answer(q)
    print(result)
    print()

print(sep)
print("End of demo session")
print(sep)
