"""Extract technical and soft skills from resume text."""

import re

# Skill -> category. The order is also the display order.
SKILL_CATEGORIES = {
    "Languages": [
        "Python",
        "Java",
        "C++",
        "C#",
        "JavaScript",
        "TypeScript",
        "Go",
        "Rust",
        "R",
        "SQL",
        "Scala",
        "Bash",
    ],
    "Data": [
        "Pandas",
        "NumPy",
        "spaCy",
        "Matplotlib",
        "Seaborn",
        "Plotly",
        "SciPy",
        "Statistics",
        "Excel",
        "Power BI",
        "Tableau",
        "Spark",
        "Hadoop",
        "Kafka",
        "Airflow",
        "dbt",
        "Snowflake",
        "BigQuery",
        "PostgreSQL",
        "MySQL",
        "MongoDB",
        "Redis",
    ],
    "Machine Learning": [
        "Machine Learning",
        "Deep Learning",
        "NLP",
        "Computer Vision",
        "TensorFlow",
        "PyTorch",
        "Scikit-learn",
        "Keras",
        "XGBoost",
        "Hugging Face",
        "Transformers",
        "LLM",
        "Generative AI",
        "RAG",
        "LangChain",
        "LlamaIndex",
        "ChromaDB",
        "Vector Database",
        "Prompt Engineering",
        "MLOps",
        "MLflow",
        "Fine-tuning",
    ],
    "Cloud & DevOps": [
        "AWS",
        "Azure",
        "GCP",
        "Docker",
        "Kubernetes",
        "Git",
        "GitHub Actions",
        "CI/CD",
        "Linux",
        "Terraform",
        "FastAPI",
        "Flask",
        "Streamlit",
        "Django",
        "React",
        "Node.js",
        "REST API",
    ],
    "Soft Skills": [
        "Leadership",
        "Communication",
        "Teamwork",
        "Problem Solving",
        "Agile",
        "Scrum",
        "Project Management",
    ],
}

# Flat list kept for backwards compatibility.
SKILLS = [skill for group in SKILL_CATEGORIES.values() for skill in group]


def _pattern(skill):
    """Match a skill only on word boundaries, so 'R' does not match 'your'."""

    escaped = re.escape(skill)

    return re.compile(
        r"(?<![a-z0-9+#])" + escaped + r"(?![a-z0-9+#])",
        re.IGNORECASE,
    )


_PATTERNS = [(skill, _pattern(skill)) for skill in SKILLS]


def extract_skills(text):
    """Return the skills found in the text, in display order."""

    if not text:
        return []

    text = str(text)

    return [
        skill
        for skill, pattern in _PATTERNS
        if pattern.search(text)
    ]


def group_skills(skills):
    """Group a list of skills by category. Unknown skills go to 'Other'."""

    skills_lower = {str(skill).lower() for skill in skills}

    grouped = {}

    for category, items in SKILL_CATEGORIES.items():

        found = [
            item
            for item in items
            if item.lower() in skills_lower
        ]

        if found:
            grouped[category] = found

    known = {
        item.lower()
        for items in SKILL_CATEGORIES.values()
        for item in items
    }

    extra = [
        str(skill)
        for skill in skills
        if str(skill).lower() not in known
    ]

    if extra:
        grouped["Other"] = extra

    return grouped


if __name__ == "__main__":

    sample = (
        "Built RAG pipelines with LangChain and ChromaDB, "
        "wrote Python and SQL, deployed on AWS with Docker."
    )

    print(extract_skills(sample))
