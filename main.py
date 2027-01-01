import os

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from groq import Groq

load_dotenv()

app = Flask(__name__)
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


def ask_groq(system_prompt, user_prompt, temperature):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_completion_tokens=2048,
        reasoning_effort="low",
    )
    return (response.choices[0].message.content or "").strip()


def reply(system_prompt, user_prompt, temperature):
    try:
        answer = ask_groq(system_prompt, user_prompt, temperature)
    except Exception as e:
        app.logger.exception("Groq request failed")
        return jsonify({"response": f"Error: {e}"}), 500
    return jsonify({"response": answer or "No answer returned. Please try again."}), 200


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    if not question:
        return jsonify({"response": "Please enter a question."}), 400
    return reply("Act like a helpful personal assistant", question, 0.7)


@app.route("/summarize", methods=["POST"])
def summarize():
    email_text = request.form.get("email", "").strip()
    if not email_text:
        return jsonify({"response": "Please paste an email."}), 400
    prompt = f"Summarize the following email in 2-3 sentences:\n\n{email_text}"
    return reply("Act like an expert email assistant", prompt, 0.3)


if __name__ == "__main__":
    app.run(debug=True)