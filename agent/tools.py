
"""
AI Law Agent — Tool Definitions
4 Tools: 2 Custom + 2 Built-in

Custom Tool 1: constitution_search
    RAG over the Constitution of Pakistan (ChromaDB)

Custom Tool 2: legal_document_analyzer
    Extract information from legal documents

Built-in Tool 1: tavily_search
    Live internet search

Built-in Tool 2: calculator
    Safe mathematical calculations
"""

import ast
import hashlib
import math
import os
import re
from pathlib import Path

# ── External Dependencies ─────────────────────────────────────────────────────
import chromadb
from langchain.tools import tool
from sentence_transformers import SentenceTransformer

# ── Constants ─────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).parent.parent

CHROMA_DIR = str(_ROOT / "chroma_db")

COLLECTION_NAME = "pakistan_constitution"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.25

TOP_K = 4


# ── Singleton Embedding Model ─────────────────────────────────────────────────

_embed_model = None


def get_embed_model() -> SentenceTransformer:
    """
    Load the embedding model only once.

    This prevents repeatedly loading the model
    whenever constitution_search is called.
    """

    global _embed_model

    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    return _embed_model


# ── ChromaDB Collection ───────────────────────────────────────────────────────

def _get_collection():

    client = chromadb.PersistentClient(
        path=CHROMA_DIR
    )

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM TOOL 1 — Constitution Search (RAG)
# ══════════════════════════════════════════════════════════════════════════════

@tool
def constitution_search(query: str) -> str:
    """
    Search the Constitution of the Islamic Republic of Pakistan (1973)
    for relevant Articles, provisions, fundamental rights, and
    constitutional clauses using semantic similarity search.

    Use this tool for questions about:

    - Specific Articles (Article 10A, Article 19, Article 25, etc.)
    - Fundamental rights
    - Freedom of speech
    - Right to life and education
    - Government structure
    - President, Prime Minister, Parliament, and Judiciary
    - Principles of Policy
    - Constitutional amendments
    - Pakistani constitutional law in general

    Input:
        A natural-language query about Pakistani constitutional law.

    Returns:
        Relevant constitutional text with Article references
        and relevance scores.
    """

    try:

        collection = _get_collection()

        if collection.count() == 0:

            return (
                "The Constitution has not been indexed yet. "
                "Please index the Constitution PDF first."
            )

        # Generate query embedding
        model = get_embed_model()

        query_vec = model.encode(query).tolist()

        # Semantic similarity search
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=TOP_K,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        docs = results["documents"][0]

        metas = results["metadatas"][0]

        dists = results["distances"][0]

        if not docs:

            return (
                "No relevant constitutional provisions "
                "were found for this query."
            )

        output_parts = []

        seen = set()

        for doc, meta, dist in zip(docs, metas, dists):

            # Convert cosine distance into approximate similarity
            similarity = max(
                0.0,
                1.0 - (dist / 2.0)
            )

            if similarity < SIMILARITY_THRESHOLD:
                continue

            # Remove duplicate documents
            fingerprint = hashlib.md5(
                doc[:80].encode()
            ).hexdigest()

            if fingerprint in seen:
                continue

            seen.add(fingerprint)

            article_ref = meta.get("article", "")

            page = meta.get("page", "")

            ref = (
                f"Article {article_ref}"
                if article_ref
                else f"Page {page}"
            )

            output_parts.append(
                f"**[{ref}]** "
                f"Relevance: {similarity:.0%}\n"
                f"{doc.strip()}\n"
                f"{'─' * 50}"
            )

        if not output_parts:

            return (
                "No constitutional provisions above the "
                "relevance threshold were found. "
                "Try rephrasing your query."
            )

        header = (
            f"**{len(output_parts)} relevant provision(s) "
            f"from the Constitution of Pakistan:**\n\n"
        )

        return header + "\n\n".join(output_parts)

    except Exception as e:

        return (
            "An error occurred during constitutional search: "
            f"{str(e)}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM TOOL 2 — Legal Document Analyzer
# ══════════════════════════════════════════════════════════════════════════════

@tool
def legal_document_analyzer(document_text: str) -> str:
    """
    Analyze a legal document and extract structured information.

    Extracts:

    - Document type
    - Key dates
    - Monetary values
    - Legal sections and Articles
    - Key clauses
    - Basic document statistics

    Use this tool when the user provides a legal document and asks for:

    - Document analysis
    - Contract explanation
    - Summary of contract terms
    - Extraction of important clauses
    - Identification of parties and obligations

    Input:
        Full text of a legal document.

    Returns:
        Structured legal document analysis report.
    """

    if not document_text or len(document_text.strip()) < 30:

        return (
            "Document is too short or empty. "
            "Please provide the full document text."
        )

    text = document_text.strip()

    # ── 1. Detect Document Type ───────────────────────────────────────────────

    type_patterns = {

        "Rental / Lease Agreement": [
            "rent", "lease", "tenant", "landlord",
            "premises", "lessee", "lessor"
        ],

        "Employment Contract": [
            "employee", "employer", "salary",
            "employment", "probation", "notice period"
        ],

        "Sale / Purchase Agreement": [
            "sale", "purchase", "buyer", "seller",
            "consideration", "vendor", "purchaser"
        ],

        "Partnership Deed": [
            "partner", "partnership",
            "profit sharing", "capital contribution"
        ],

        "Power of Attorney": [
            "power of attorney", "authorize",
            "principal", "attorney-in-fact"
        ],

        "Legal Notice": [
            "legal notice", "demand notice",
            "take notice", "failing which", "legal action"
        ],

        "Affidavit": [
            "affidavit", "deponent",
            "solemnly affirm", "sworn", "notary"
        ],

        "Loan Agreement": [
            "loan", "borrower", "lender",
            "repayment", "interest rate", "principal amount"
        ],

        "MOU": [
            "memorandum of understanding",
            "mutual understanding", "mou"
        ],
    }

    detected_type = "General Legal Document"

    max_matches = 0

    lower_text = text.lower()

    for dtype, keywords in type_patterns.items():

        matches = sum(
            1 for kw in keywords
            if kw.lower() in lower_text
        )

        if matches > max_matches:

            max_matches = matches

            detected_type = dtype

    # ── 2. Extract Dates ──────────────────────────────────────────────────────

    date_pats = [

        r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b",

        (
            r"\b\d{1,2}\s+"
            r"(?:January|February|March|April|May|June|July|"
            r"August|September|October|November|December)"
            r"\s+\d{4}\b"
        ),

        (
            r"\b(?:January|February|March|April|May|June|July|"
            r"August|September|October|November|December)"
            r"\s+\d{1,2},?\s+\d{4}\b"
        ),

        r"\b\d{4}-\d{2}-\d{2}\b",
    ]

    dates = []

    for pat in date_pats:

        dates.extend(
            re.findall(
                pat,
                text,
                re.IGNORECASE
            )
        )

    dates = list(dict.fromkeys(dates))[:8]

    # ── 3. Extract Monetary Values ────────────────────────────────────────────

    money = re.findall(

        r"(?:PKR|Rs\.?|USD|\$|£|EUR)\s*[\d,]+(?:\.\d{1,2})?"
        r"|\b[\d,]+(?:\.\d{1,2})?\s*"
        r"(?:rupees?|dollars?|pounds?)\b",

        text,

        re.IGNORECASE,
    )

    money = list(dict.fromkeys(money))[:8]

    # ── 4. Extract Legal References ───────────────────────────────────────────

    refs = re.findall(

        r"\b(?:Article|Section|Clause|Schedule|Annexure)"
        r"\s+\d+[A-Za-z]?(?:\([a-z0-9]\))?",

        text,

        re.IGNORECASE,
    )

    refs = list(dict.fromkeys(refs))[:8]

    # ── 5. Identify Key Clauses ───────────────────────────────────────────────

    clause_map = {

        "Termination / Cancellation": [
            "terminat", "cancel",
            "end of agreement", "expire"
        ],

        "Payment Terms": [
            "payment", "due date",
            "installment", "advance", "deposit"
        ],

        "Obligations / Duties": [
            "shall", "must",
            "is required to", "obliged"
        ],

        "Penalty / Damages": [
            "penalty", "damages",
            "compensation", "liable", "default"
        ],

        "Dispute Resolution / Jurisdiction": [
            "jurisdiction", "arbitration",
            "dispute", "court"
        ],

        "Confidentiality / NDA": [
            "confidential",
            "non-disclosure", "proprietary"
        ],

        "Governing Law": [
            "governed by",
            "applicable law", "laws of pakistan"
        ],

        "Renewal / Extension": [
            "renew", "extend",
            "continuation", "roll over"
        ],

        "Notice Period": [
            "notice period",
            "days notice", "written notice"
        ],
    }

    found_clauses = [

        name

        for name, keywords in clause_map.items()

        if any(
            keyword.lower() in lower_text
            for keyword in keywords
        )
    ]

    # ── 6. Format Output ─────────────────────────────────────────────────────

    def bullet_list(items, fallback):

        return (
            "\n".join(f"   • {item}" for item in items)
            if items
            else f"   • {fallback}"
        )

    report = f"""
**LEGAL DOCUMENT ANALYSIS REPORT**

{'=' * 48}

**Document Type:** {detected_type}

**Statistics:** {len(text.split()):,} words | {len(text):,} characters

**Dates Found:**
{bullet_list(dates, "No explicit dates detected")}

**Monetary Values:**
{bullet_list(money, "No monetary values detected")}

**Legal References:**
{bullet_list(refs, "No specific legal sections referenced")}

**Key Clauses Identified:**
{
    chr(10).join(f"   ✓ {clause}" for clause in found_clauses)
    if found_clauses
    else "   • No standard clauses detected"
}

⚠️ Automated analysis only — consult a qualified attorney for legal advice.
"""

    return report


# ══════════════════════════════════════════════════════════════════════════════
# BUILT-IN TOOL 1 — Tavily Web Search
# ══════════════════════════════════════════════════════════════════════════════

def _build_web_search_tool():
    """
    Build Tavily search tool.

    If TAVILY_API_KEY is configured, use the actual Tavily API.
    Otherwise, return a fallback tool explaining that search is unavailable.
    """

    if os.environ.get("TAVILY_API_KEY"):

        from langchain_tavily import TavilySearch

        tavily = TavilySearch(
            max_results=3
        )

        @tool
        def tavily_search(query: str) -> str:
            """
            Search the internet for current Pakistani legal information.

            Use for:
            - Recent Supreme Court judgments
            - Constitutional amendments
            - Current legal news
            - Official government publications
            - Recent legal developments

            Input:
                A search query about Pakistani law.

            Returns:
                Relevant web search results.
            """

            return str(
                tavily.invoke({
                    "query": query
                })
            )

        return tavily_search

    @tool
    def tavily_search(query: str) -> str:
        """
        Search the internet for recent Pakistani legal information,
        court judgments, and constitutional amendments.
        """

        return (
            "Web search is unavailable because TAVILY_API_KEY "
            "is not configured.\n"
            "Get an API key at https://app.tavily.com\n"
            "Add TAVILY_API_KEY to your .env file."
        )

    return tavily_search


tavily_search = _build_web_search_tool()


# ══════════════════════════════════════════════════════════════════════════════
# BUILT-IN TOOL 2 — Calculator
# ══════════════════════════════════════════════════════════════════════════════

@tool
def calculator(expression: str) -> str:
    """
    Perform safe mathematical calculations for legal and financial computations.

    Use for:

    - Compensation amounts: 50000 * 6
    - Simple interest: 1000000 * 0.12 * 2
    - Compound interest: 1000000 * (1 + 0.12) ** 3
    - Penalty calculations: 25000 * 18 * 1.05
    - Any arithmetic in a legal or financial context.

    Supported operators:
        +, -, *, /, //, %, ** and parentheses.

    Input:
        A mathematical expression as a string.

    Returns:
        The calculated result.
    """

    # Supported arithmetic operators
    operators = {

        ast.Add: lambda a, b: a + b,

        ast.Sub: lambda a, b: a - b,

        ast.Mult: lambda a, b: a * b,

        ast.Div: lambda a, b: a / b,

        ast.FloorDiv: lambda a, b: a // b,

        ast.Mod: lambda a, b: a % b,

        ast.Pow: lambda a, b: a ** b,
    }

    def evaluate(node):

        # Expression
        if isinstance(node, ast.Expression):

            return evaluate(node.body)

        # Numbers only
        if isinstance(node, ast.Constant):

            if type(node.value) not in (int, float):

                raise ValueError(
                    "Only numbers are allowed."
                )

            return node.value

        # Unary operators
        if isinstance(node, ast.UnaryOp):

            value = evaluate(node.operand)

            if isinstance(node.op, ast.UAdd):

                return value

            if isinstance(node.op, ast.USub):

                return -value

            raise ValueError(
                "Unsupported unary operator."
            )

        # Binary operators
        if isinstance(node, ast.BinOp):

            op_type = type(node.op)

            if op_type not in operators:

                raise ValueError(
                    "Unsupported mathematical operator."
                )

            left = evaluate(node.left)

            right = evaluate(node.right)

            # Prevent excessively large powers
            if op_type is ast.Pow:

                if abs(right) > 100:

                    raise ValueError(
                        "Exponent is too large."
                    )

            result = operators[op_type](
                left,
                right
            )

            if not isinstance(result, (int, float)):

                raise ValueError(
                    "Invalid calculation result."
                )

            if not math.isfinite(result):

                raise ValueError(
                    "Result is not finite."
                )

            if abs(result) > 1e100:

                raise ValueError(
                    "Result is too large."
                )

            return result

        # Reject everything else
        raise ValueError(
            "Invalid mathematical expression."
        )

    try:

        if not expression or len(expression) > 200:

            raise ValueError(
                "Invalid or excessively long expression."
            )

        # Parse expression into AST
        tree = ast.parse(
            expression,
            mode="eval"
        )

        # Evaluate safely
        result = evaluate(tree)

        # Format result
        if isinstance(result, int):

            formatted = f"{result:,}"

        else:

            formatted = f"{result:,.2f}"

        return (
            f"**Result: {formatted}**\n"
            f"Expression: `{expression}` = {formatted}"
        )

    except ZeroDivisionError:

        return "Division by zero is not allowed."

    except Exception as e:

        return f"Calculation error: {str(e)}"


# ══════════════════════════════════════════════════════════════════════════════
# EXPORT ALL TOOLS
# ══════════════════════════════════════════════════════════════════════════════

ALL_TOOLS = [
    constitution_search,
    legal_document_analyzer,
    tavily_search,
    calculator,
]
