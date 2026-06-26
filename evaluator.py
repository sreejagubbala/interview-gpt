import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY is missing. Add it to your .env file."
    )

client = Groq(api_key=api_key)


def evaluate_answer(question, answer):

    prompt = f"""
You are an AI interview evaluator.

Interview Question:
{question}

Candidate Answer:
{answer}

Evaluate the candidate's answer based on:

1. Technical Accuracy
2. Relevance
3. Clarity
4. Completeness

Provide:

- Overall Score out of 100
- Strengths
- Areas for Improvement
- Detailed Feedback
- Suggested Better Answer
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content