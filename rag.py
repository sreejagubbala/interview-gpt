"""Retrieval-Augmented Generation over the interview question bank.

The question bank is the PDF that ships with the app. Retrieval uses Chroma +
sentence-transformer embeddings when those packages are available. If they are
not, the app falls back to a light keyword retriever, so the UI still works on
small hosting plans.
"""

import random
import re
from dataclasses import dataclass, field


# ---------------------------------------------------------
# SECTION HEADINGS IN THE QUESTION PDF
# ---------------------------------------------------------

TOPIC_HEADINGS = {
    "python": "Python",
    "sql": "SQL",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "machine learning": "Machine Learning",
    "statistics": "Statistics",
    "deep learning": "Deep Learning",
    "natural language processing": "NLP",
    "nlp": "NLP",
    "generative ai": "Generative AI",
    "prompt engineering": "Prompt Engineering",
    "rag": "RAG",
    "langchain": "LangChain",
    "chromadb": "ChromaDB",
    "vector databases": "Vector Databases",
    "fastapi": "FastAPI",
    "streamlit": "Streamlit",
    "docker": "Docker",
    "git & github": "Git & GitHub",
    "linux": "Linux",
    "aws basics": "AWS",
    "dbms": "DBMS",
    "object-oriented programming": "OOP",
    "oop": "OOP",
    "operating systems": "Operating Systems",
    "computer networks": "Computer Networks",
    "system design basics": "System Design",
    "data structures": "Data Structures",
    "algorithms": "Algorithms",
    "coding & problem solving": "Problem Solving",
    "hr & behavioral interview questions": "Behavioral",
    "project-based questions": "Projects",
}

PART_TOPICS = {
    1: "Python & SQL",
    2: "Data & ML",
    3: "Generative AI",
    4: "Tools & Cloud",
    5: "CS Fundamentals",
    6: "DSA & Behavioral",
}

QUESTION_STARTERS = (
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
    "tell me",
    "walk me",
    "walk through",
)

# Keyword hints used to match questions to a target role.
ROLE_KEYWORDS = {
    "Data Scientist": [
        "machine learning", "statistics", "python", "pandas", "numpy",
        "model", "feature", "regression", "classification", "sql",
    ],
    "ML Engineer": [
        "machine learning", "deep learning", "python", "docker", "fastapi",
        "model", "deploy", "pipeline", "mlops", "tensorflow", "pytorch",
    ],
    "Data Analyst": [
        "sql", "pandas", "excel", "statistics", "dashboard", "tableau",
        "power bi", "data cleaning", "python",
    ],
    "AI / GenAI Engineer": [
        "rag", "langchain", "llm", "prompt", "vector", "embedding",
        "chromadb", "generative ai", "python",
    ],
    "Software Engineer": [
        "oop", "data structures", "algorithms", "dbms", "operating systems",
        "networks", "system design", "python", "git",
    ],
    "General": [],
}


# ---------------------------------------------------------
# DATA TYPES
# ---------------------------------------------------------

@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def _normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _canonical_topic(line):
    """Return the section name if the line is a section heading."""

    clean = re.sub(r"^\s*(?:\d+[\.\)]|[-•*])\s*", "", line).strip()

    clean = re.sub(r"\s+", " ", clean).lower()

    return TOPIC_HEADINGS.get(clean)


def _part_topic(line):
    """Return the section label for a 'Part 1 - ...' heading."""

    clean = re.sub(r"^\s*(?:\d+[\.\)]|[-\u2022*])\s*", "", line).strip()

    match = re.match(r"^part\s+(\d+)\b", clean, re.IGNORECASE)

    if match:
        return PART_TOPICS.get(int(match.group(1)), "General")

    return None


def _infer_topic(question, fallback="General"):
    """Pick the most specific topic that the question text mentions."""

    lower = question.lower()

    best = None

    for key, display in TOPIC_HEADINGS.items():

        if len(key) < 3:
            continue

        pattern = r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])"

        if re.search(pattern, lower):

            if best is None or len(key) > len(best[0]):
                best = (key, display)

    return best[1] if best else fallback


def _merge_wrapped_lines(lines):
    """Join questions that the PDF wrapped onto a second line."""

    merged = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        if (
            merged
            and not merged[-1].endswith(("?", ".", ":"))
            and line[0].islower()
        ):

            merged[-1] = merged[-1] + " " + line

        else:

            merged.append(line)

    return merged


def _questions_from_line(line):
    """Split one line of the PDF into question strings."""

    clean = re.sub(r"^\s*(?:\d+[\.\)]|[-•*])\s*", "", line).strip()

    clean = re.sub(r"^\d+[\.\)]\s*", "", clean)

    if len(clean) < 15:
        return []

    if "?" in clean:

        parts = re.split(r"(?<=\?)\s+", clean)

        return [
            part.strip()
            for part in parts
            if len(part.strip()) > 15 and "?" in part
        ]

    lower = clean.lower()

    if lower.startswith(QUESTION_STARTERS):

        return [clean.rstrip(".") + "?"]

    return []


def _parse_question_bank(text):

    bank = []

    seen = set()

    topic = "General"

    lines = _merge_wrapped_lines(
        text.replace("\r", "\n").split("\n")
    )

    for line in lines:

        if line.lower().startswith("ai interview coach"):
            continue

        heading = _canonical_topic(line)

        if heading:
            topic = heading
            continue

        part_topic = _part_topic(line)

        if part_topic:
            topic = part_topic
            continue

        for question in _questions_from_line(line):

            question = re.sub(r"\s+", " ", question).strip()

            key = _normalize(question)

            if key not in seen:

                seen.add(key)

                bank.append(
                    {
                        "question": question,
                        "topic": _infer_topic(question, topic),
                    }
                )

    return bank


# ---------------------------------------------------------
# PDF READING
# ---------------------------------------------------------

def _read_pdf_text(pdf_path):

    try:

        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:

            pages = [
                page.extract_text() or ""
                for page in pdf.pages
            ]

        return "\n".join(pages)

    except ImportError:

        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )


def extract_questions(text):
    """Extract question strings from raw text (kept for compatibility)."""

    return [
        item["question"]
        for item in _parse_question_bank(text or "")
    ]


def load_question_bank(pdf_path):

    texts = _read_pdf_text(pdf_path)

    bank = _parse_question_bank(texts)

    if not bank:

        raise ValueError(
            "No questions were found in the question bank PDF."
        )

    return bank


# ---------------------------------------------------------
# KEYWORD RETRIEVER (FALLBACK)
# ---------------------------------------------------------

class KeywordRetriever:
    """Light retriever used when Chroma or embeddings are unavailable."""

    engine = "keyword"

    def __init__(self, bank):

        self.bank = bank

    def similarity_search(self, query, k=8):

        terms = {
            term
            for term in re.findall(r"[a-z0-9+#\.]{2,}", str(query).lower())
            if term not in {"and", "the", "for", "with", "that", "this", "from"}
        }

        scored = []

        for entry in self.bank:

            haystack = f"{entry['topic']} {entry['question']}".lower()

            score = sum(1 for term in terms if term in haystack)

            scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        return [
            Document(
                page_content=entry["question"],
                metadata={"topic": entry["topic"]},
            )
            for _, entry in scored[:k]
        ]


# ---------------------------------------------------------
# VECTOR STORE
# ---------------------------------------------------------

def create_vector_store(pdf_path):

    bank = load_question_bank(pdf_path)

    try:

        from langchain_community.vectorstores import Chroma

        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True},
        )

        documents = [
            Document(
                page_content=f"{entry['topic']}: {entry['question']}",
                metadata={"topic": entry["topic"]},
            )
            for entry in bank
        ]

        store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
        )

        store.bank = bank
        store.engine = "chroma"

        return store

    except Exception:

        # Missing packages, no internet for the model download, or a
        # blocked embedding backend: keep the interview usable.
        return KeywordRetriever(bank)


# ---------------------------------------------------------
# QUESTION SELECTION
# ---------------------------------------------------------

def _count_hits(text, keywords):

    text = text.lower()

    hits = 0

    for keyword in keywords:

        keyword = str(keyword).lower().strip()

        if not keyword:
            continue

        pattern = r"(?<![a-z0-9+#])" + re.escape(keyword) + r"(?![a-z0-9+#])"

        if re.search(pattern, text):
            hits += 1

    return hits


def _difficulty_score(question, difficulty):

    lower = question.lower()

    basics = ("what is", "what are", "define", "explain", "describe", "difference between")
    advanced = ("design", "optimize", "scale", "production", "trade-off", "tradeoff",
                "implement", "architecture", "debug", "why", "how would you")

    base = len(question) / 120.0

    if difficulty == "Warm-up":

        return (2 if lower.startswith(basics) else 0) - (2 if lower.startswith(advanced) else 0) - base

    if difficulty == "Hard":

        return (2 if any(word in lower for word in advanced) else 0) + base

    return 0.5 - abs(base - 0.6)


def generate_question_entry(
    vectordb,
    skills=None,
    role="General",
    difficulty="Standard",
    exclude=None,
    topic=None,
):
    """Pick one question and return it with its topic."""

    skills = [skill for skill in (skills or []) if skill]

    excluded = {_normalize(question) for question in (exclude or [])}

    bank = getattr(vectordb, "bank", None)

    if bank:

        pool = list(bank)

    else:

        query = (
            "technical interview question for a candidate with skills in "
            + (", ".join(skills) if skills else "Python, SQL and machine learning")
        )

        docs = vectordb.similarity_search(query, k=20)

        pool = []

        for doc in docs:

            for question in extract_questions(doc.page_content):

                pool.append(
                    {
                        "question": question,
                        "topic": doc.metadata.get("topic", "General"),
                    }
                )

    if not pool:

        raise ValueError("The question bank is empty.")

    candidates = [
        entry
        for entry in pool
        if _normalize(entry["question"]) not in excluded
    ]

    if not candidates:

        # Every question has been used: allow repeats instead of failing.
        candidates = pool

    if topic:

        topic_matches = [
            entry
            for entry in candidates
            if entry["topic"] == topic
        ]

        candidates = topic_matches or candidates

    role_keywords = ROLE_KEYWORDS.get(role, [])

    skill_keywords = [skill.lower() for skill in skills]

    ranked = []

    for entry in candidates:

        text = f"{entry['topic']} {entry['question']}"

        relevance = (
            3 * _count_hits(text, skill_keywords)
            + 2 * _count_hits(text, role_keywords)
        )

        score = (
            relevance
            + _difficulty_score(entry["question"], difficulty)
            + random.random()
        )

        ranked.append((score, relevance, entry))

    ranked.sort(key=lambda item: item[0], reverse=True)

    top = ranked[:8]

    shortlist = [entry for _, _, entry in top]

    if skills or role_keywords:

        relevant = [
            entry
            for _, relevance, entry in top
            if relevance > 0
        ]

        shortlist = relevant or shortlist

    return random.choice(shortlist)


def generate_question(
    vectordb,
    skills=None,
    role="General",
    difficulty="Standard",
    exclude=None,
    topic=None,
):
    """Pick one question that fits the skills, role and difficulty."""

    return generate_question_entry(
        vectordb,
        skills=skills,
        role=role,
        difficulty=difficulty,
        exclude=exclude,
        topic=topic,
    )["question"]


# ---------------------------------------------------------
# MANUAL TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    store = create_vector_store("Interview_Questions.pdf")

    bank = getattr(store, "bank", [])

    print(f"Engine: {store.engine} | Questions: {len(bank)}")

    asked = []

    for _ in range(5):

        question = generate_question(
            store,
            skills=["Python", "NumPy", "Machine Learning"],
            role="Data Scientist",
            difficulty="Standard",
            exclude=asked,
        )

        asked.append(question)

        print("-", question)
