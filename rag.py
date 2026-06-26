# rag.py

import re
import random

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# ---------------------------------------------------------
# CREATE VECTOR STORE
# ---------------------------------------------------------

def create_vector_store(pdf_file):

    loader = PyPDFLoader(pdf_file)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectordb


# ---------------------------------------------------------
# EXTRACT QUESTIONS FROM RETRIEVED DOCUMENT
# ---------------------------------------------------------

def extract_questions(text):

    questions = []

    # Normalize line breaks
    text = text.replace("\r", "\n")

    # Remove excessive spaces
    lines = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    for line in lines:

        # Remove bullet/numbering
        clean = re.sub(
            r"^\s*(?:\d+[\.\)]|[-•*])\s*",
            "",
            line
        ).strip()

        if not clean:
            continue

        # Ignore obvious headings
        lower = clean.lower()

        if lower in [
            "python",
            "sql",
            "pandas",
            "numpy",
            "machine learning",
            "statistics",
            "deep learning",
            "natural language processing",
            "nlp",
            "generative ai",
            "prompt engineering",
            "rag",
            "langchain",
            "chromadb",
            "vector databases",
            "fastapi",
            "streamlit",
            "docker",
            "git & github",
            "linux",
            "aws basics",
            "dbms",
            "object-oriented programming",
            "oop",
            "operating systems",
            "computer networks",
            "system design basics",
            "data structures",
            "algorithms",
            "coding & problem solving",
            "hr & behavioral interview questions",
            "project-based questions"
        ]:
            continue

        # A real question normally contains ?
        if "?" in clean:

            # If a retrieved chunk contains multiple questions,
            # separate them.
            parts = re.split(r"(?<=\?)\s+", clean)

            for part in parts:

                part = part.strip()

                if len(part) > 15 and "?" in part:
                    questions.append(part)

        else:

            # Handle question-bank lines that don't end in ?
            # Example:
            # "NumPy interview question 3."
            if len(clean) > 15:

                # Avoid sentences that clearly aren't questions
                question_keywords = [
                    "what",
                    "why",
                    "how",
                    "explain",
                    "describe",
                    "difference",
                    "define",
                    "when",
                    "which",
                    "can you",
                    "have you",
                    "tell me"
                ]

                if any(
                    clean.lower().startswith(keyword)
                    for keyword in question_keywords
                ):
                    questions.append(clean + "?")


    # Remove duplicates
    unique_questions = []

    seen = set()

    for question in questions:

        question = question.strip()

        # Clean numbering accidentally left inside
        question = re.sub(
            r"^\d+[\.\)]\s*",
            "",
            question
        )

        # Remove duplicate spaces
        question = re.sub(
            r"\s+",
            " ",
            question
        )

        key = question.lower()

        if key not in seen:
            seen.add(key)
            unique_questions.append(question)

    return unique_questions


# ---------------------------------------------------------
# PERSONALIZED QUESTION GENERATION
# ---------------------------------------------------------

def generate_question(vectordb, skills):

    # -----------------------------------------------------
    # Build personalized RAG query
    # -----------------------------------------------------

    if skills:

        skill_text = ", ".join(skills)

        query = (
            "technical interview question for a candidate with "
            f"skills in {skill_text}. "
            "Retrieve questions specifically relevant to these skills."
        )

    else:

        query = (
            "technical interview questions covering Python, SQL, "
            "data science, machine learning and programming"
        )


    # -----------------------------------------------------
    # Retrieve relevant chunks
    # -----------------------------------------------------

    docs = vectordb.similarity_search(
        query,
        k=8
    )

    if not docs:
        return "No relevant interview question found."


    # -----------------------------------------------------
    # Extract individual questions
    # -----------------------------------------------------

    all_questions = []

    for doc in docs:

        extracted = extract_questions(
            doc.page_content
        )

        all_questions.extend(extracted)


    # -----------------------------------------------------
    # Remove duplicates
    # -----------------------------------------------------

    unique_questions = []

    seen = set()

    for question in all_questions:

        key = question.lower().strip()

        if key not in seen:
            seen.add(key)
            unique_questions.append(question)


    # -----------------------------------------------------
    # Return ONLY ONE question
    # -----------------------------------------------------

    if unique_questions:

        return random.choice(
            unique_questions[:15]
        )


    # -----------------------------------------------------
    # Fallback
    # -----------------------------------------------------

    return (
        "Explain one important concept related to "
        f"{skills[0] if skills else 'your technical skills'}."
    )


# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    pdf_file = "Interview_Questions.pdf"

    vectordb = create_vector_store(
        pdf_file
    )

    skills = [
        "Python",
        "NumPy",
        "Machine Learning"
    ]

    for i in range(5):

        print(
            generate_question(
                vectordb,
                skills
            )
        )

        print("-" * 60)