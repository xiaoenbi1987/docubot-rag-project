"""
Core DocuBot class responsible for:
- Loading documents from the docs/ folder
- Building a simple retrieval index (Phase 1)
- Retrieving relevant snippets (Phase 1)
- Supporting retrieval only answers
- Supporting RAG answers when paired with Gemini (Phase 2)
"""

import os
import glob

# Common words that show up in almost every document and don't tell us
# anything about what the user is actually asking. We ignore these when
# scoring, so a question like "How do I ..." doesn't match every document
# just because of the words "how" and "do".
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "do", "does", "did", "how", "what", "where", "which", "who", "when",
    "i", "you", "it", "this", "that", "in", "on", "of", "to", "for",
    "and", "or", "as", "at", "by", "from", "with", "if", "not",
}


class DocuBot:
    def __init__(self, docs_folder="docs", llm_client=None):
        """
        docs_folder: directory containing project documentation files
        llm_client: optional Gemini client for LLM based answers
        """
        self.docs_folder = docs_folder
        self.llm_client = llm_client

        # Load documents into memory
        self.documents = self.load_documents()  # List of (filename, text)

        # Split documents into smaller paragraph sized chunks. Retrieval
        # works over these chunks instead of whole documents, so answers
        # stay short and focused.
        self.chunks = self.chunk_documents(self.documents)  # List of (filename, chunk_text)

        # Build a retrieval index (implemented in Phase 1)
        self.index = self.build_index(self.chunks)

    # -----------------------------------------------------------
    # Document Loading
    # -----------------------------------------------------------

    def load_documents(self):
        """
        Loads all .md and .txt files inside docs_folder.
        Returns a list of tuples: (filename, text)
        """
        docs = []
        pattern = os.path.join(self.docs_folder, "*.*")
        for path in glob.glob(pattern):
            if path.endswith(".md") or path.endswith(".txt"):
                with open(path, "r", encoding="utf8") as f:
                    text = f.read()
                filename = os.path.basename(path)
                docs.append((filename, text))
        return docs

    # -----------------------------------------------------------
    # Chunking (Phase 3)
    # -----------------------------------------------------------

    def chunk_documents(self, documents, max_chunk_chars=500):
        """
        Splits each document into smaller pieces so retrieval can return
        a focused paragraph instead of an entire file.

        Strategy:
        - First split each document on blank lines (paragraph breaks).
        - If a paragraph is still very long, cut it into fixed size
          pieces of max_chunk_chars characters.

        Returns a list of (filename, chunk_text) tuples.
        """
        chunks = []
        for filename, text in documents:
            paragraphs = text.split("\n\n")
            for paragraph in paragraphs:
                paragraph = paragraph.strip()
                if paragraph == "":
                    continue

                if len(paragraph) <= max_chunk_chars:
                    chunks.append((filename, paragraph))
                else:
                    start = 0
                    while start < len(paragraph):
                        piece = paragraph[start:start + max_chunk_chars]
                        chunks.append((filename, piece))
                        start += max_chunk_chars

        return chunks

    # -----------------------------------------------------------
    # Index Construction (Phase 1)
    # -----------------------------------------------------------

    def build_index(self, documents):
        """
        TODO (Phase 1):
        Build a tiny inverted index mapping lowercase words to the documents
        they appear in.

        Example structure:
        {
            "token": ["AUTH.md", "API_REFERENCE.md"],
            "database": ["DATABASE.md"]
        }

        Keep this simple: split on whitespace, lowercase tokens,
        ignore punctuation if needed.
        """
        index = {}
        for filename, text in documents:
            words = text.lower().split()
            for word in words:
                cleaned = word.strip(".,!?:;()[]{}\"'`")
                if cleaned == "":
                    continue
                if cleaned not in index:
                    index[cleaned] = []
                if filename not in index[cleaned]:
                    index[cleaned].append(filename)
        return index

    # -----------------------------------------------------------
    # Scoring and Retrieval (Phase 1)
    # -----------------------------------------------------------

    def score_document(self, query, text):
        """
        TODO (Phase 1):
        Return a simple relevance score for how well the text matches the query.

        Suggested baseline:
        - Convert query into lowercase words
        - Count how many appear in the text
        - Return the count as the score
        """
        query_words = query.lower().split()
        text_lower = text.lower()

        score = 0
        for word in query_words:
            cleaned = word.strip(".,!?:;()[]{}\"'`")
            if cleaned == "" or cleaned in STOP_WORDS:
                continue
            score += text_lower.count(cleaned)

        return score

    def retrieve(self, query, top_k=3):
        """
        TODO (Phase 1):
        Use the index and scoring function to select top_k relevant document snippets.

        Return a list of (filename, text) sorted by score descending.
        """
        scored_documents = []
        for filename, text in self.chunks:
            score = self.score_document(query, text)
            if score > 0:
                scored_documents.append((score, filename, text))

        scored_documents.sort(key=lambda item: item[0], reverse=True)

        results = [(filename, text) for score, filename, text in scored_documents]
        return results[:top_k]

    # -----------------------------------------------------------
    # Answering Modes
    # -----------------------------------------------------------

    def answer_retrieval_only(self, query, top_k=3):
        """
        Phase 1 retrieval only mode.
        Returns raw snippets and filenames with no LLM involved.
        """
        snippets = self.retrieve(query, top_k=top_k)

        if not snippets:
            return "I do not know based on these docs."

        formatted = []
        for filename, text in snippets:
            formatted.append(f"[{filename}]\n{text}\n")

        return "\n---\n".join(formatted)

    def answer_rag(self, query, top_k=3):
        """
        Phase 2 RAG mode.
        Uses student retrieval to select snippets, then asks Gemini
        to generate an answer using only those snippets.
        """
        if self.llm_client is None:
            raise RuntimeError(
                "RAG mode requires an LLM client. Provide a GeminiClient instance."
            )

        snippets = self.retrieve(query, top_k=top_k)

        if not snippets:
            return "I do not know based on these docs."

        return self.llm_client.answer_from_snippets(query, snippets)

    # -----------------------------------------------------------
    # Bonus Helper: concatenated docs for naive generation mode
    # -----------------------------------------------------------

    def full_corpus_text(self):
        """
        Returns all documents concatenated into a single string.
        This is used in Phase 0 for naive 'generation only' baselines.
        """
        return "\n\n".join(text for _, text in self.documents)
