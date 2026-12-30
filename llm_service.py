"""
Smart Scholar AI - Python LLM & Flashcard / Quiz Synthesis Engine
Generates citation-grounded RAG responses, active-recall flashcard decks,
smart quiz assessments, and multi-level executive paper digests.
"""
import re

def sanitize_text(text: str) -> str:
    if not text:
        return ""
    return text.replace("\n", " ")

def synthesize_rag_response(query: str, retrieved_chunks: list, prompt_mode: str = 'academic') -> dict:
    if not retrieved_chunks:
        return {
            "text": "I couldn't find relevant passages in your uploaded study documents to answer this specific query. Please try rephrasing your question or uploading additional documents.",
            "citations": []
        }

    top_match = retrieved_chunks[0]
    second_match = retrieved_chunks[1] if len(retrieved_chunks) > 1 else None

    citations = []
    for idx, chunk in enumerate(retrieved_chunks):
        citations.append({
            "id": f"cit-{idx+1}",
            "docId": chunk["docId"],
            "docTitle": chunk["docTitle"],
            "section": chunk["section"],
            "chunkId": chunk["id"],
            "matchPercentage": chunk["matchPercentage"],
            "snippet": sanitize_text(chunk["text"][:160]) + "..."
        })

    top_clean = sanitize_text(top_match["text"][:220])
    second_clean = sanitize_text(second_match["text"][:180]) if second_match else ""

    if prompt_mode == 'eli5':
        sec_text = f" Additionally, \"{second_clean}\" [Source 2]." if second_match else ""
        answer_text = (
            f"Here is a simplified explanation based on your research materials:\n\n"
            f"In simple terms, {top_match['section']} discusses how \"{top_clean}\" [Source 1].\n\n"
            f"{sec_text}"
        )
    elif prompt_mode == 'strict':
        sec_text = f"Further details in **{second_match['docTitle']}** ({second_match['section']}) note that:\n\n> \"{second_match['text']}\" [Source 2]" if second_match else ""
        answer_text = (
            f"### Direct Academic Synthesis (Python RAG Engine)\n\n"
            f"According to **{top_match['docTitle']}** ({top_match['section']}):\n\n"
            f"> \"{top_match['text']}\" [Source 1]\n\n"
            f"{sec_text}"
        )
    else:
        # Default Academic Explanatory Mode
        first_sentence = top_match['text'].split('.')[0].strip()
        sec_text = f"- **Supporting Evidence ({second_match['section']}):** {second_match['text'][:240]}... [Source 2]\n\n" if second_match else "\n\n"
        answer_text = (
            f"Based on the retrieved context from your library (synthesized via Python RAG Engine):\n\n"
            f"**Key Insight:** {first_sentence} [Source 1].\n\n"
            f"Detailed Analysis:\n"
            f"- **Context ({top_match['section']}):** {top_match['text'][:280]}... [Source 1]\n"
            f"{sec_text}"
            f"*Grounding Summary:* Response synthesized with **{top_match['matchPercentage']}% cosine relevance confidence** against retrieved vector chunks."
        )

    return {
        "text": answer_text,
        "citations": citations
    }

def generate_flashcards_python(chunks: list) -> list:
    flashcards = []
    for idx, chunk in enumerate(chunks[:12]):
        text = chunk['text']
        if "defined as" in text.lower() or "refers to" in text.lower():
            parts = re.split(r'defined as|refers to', text, flags=re.IGNORECASE)
            if len(parts) >= 2:
                flashcards.append({
                    "id": f"fc-py-{idx}",
                    "front": f"What is {parts[0].strip()[-40:]}?",
                    "back": parts[1].strip()[:180] + ".",
                    "docTitle": chunk['docTitle'],
                    "section": chunk['section'],
                    "difficulty": "Medium",
                    "box": 1
                })
        else:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            if sentences:
                flashcards.append({
                    "id": f"fc-py-concept-{idx}",
                    "front": f"Explain the key concept of '{chunk['section']}' in {chunk['docTitle']}",
                    "back": ". ".join(sentences[:2]) + ".",
                    "docTitle": chunk['docTitle'],
                    "section": chunk['section'],
                    "difficulty": "Easy",
                    "box": 1
                })
    return flashcards

def generate_quiz_python(chunks: list) -> list:
    questions = []
    for idx, chunk in enumerate(chunks[:6]):
        sentences = [s.strip() for s in chunk['text'].split('.') if s.strip()]
        first_sent = sentences[0] if sentences else chunk['text']
        
        questions.append({
            "id": f"q-py-{idx}-mcq",
            "type": "mcq",
            "question": f"According to {chunk['section']} in '{chunk['docTitle']}', which statement is correct?",
            "options": [
                first_sent,
                "Vector cosine distance functions without matrix normalization.",
                "Quantum decoherence is unaffected by environmental thermal noise.",
                "Active recall produces no structural change in CA1 hippocampal synapses."
            ],
            "correctAnswer": 0,
            "explanation": f"Direct quote: \"{first_sent}\"",
            "citation": f"{chunk['docTitle']} - {chunk['section']}"
        })
    return questions
