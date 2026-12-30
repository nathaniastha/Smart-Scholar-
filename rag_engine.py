"""
Smart Scholar AI - Python RAG Engine
Implements TF-IDF vectorization using scikit-learn and NumPy, Cosine Similarity scoring,
2D PCA embedding projection, and sentence-boundary text chunking.
"""

import re
import math
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

STOP_WORDS = set([
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
])

def tokenize_text(text: str):
    if not text:
        return []
    clean = re.sub(r'[^a-zA-Z0-9\s_\-]', ' ', text.lower())
    tokens = [t for t in clean.split() if len(t) > 1 and t not in STOP_WORDS]
    return tokens

def chunk_document(document: dict, options: dict = None) -> list:
    if options is None:
        options = {}
    
    chunk_size = options.get('chunkSize', 320)
    chunk_overlap = options.get('chunkOverlap', 60)
    strategy = options.get('strategy', 'sentence')
    
    content = document.get('content', '')
    doc_id = document.get('id', 'doc-1')
    doc_title = document.get('title', 'Document')
    
    chunks = []
    chunk_counter = 1
    
    if strategy == 'paragraph':
        paragraphs = re.split(r'\n\s*\n', content)
        current_chunk = ''
        current_section = 'Introduction'
        
        for para in paragraphs:
            clean_p = para.strip()
            if not clean_p:
                continue
            
            heading_match = re.match(r'^(Section\s*\d+|Abstract|Conclusion|Methods|Results|[A-Z0-9\s]{3,30}:)', clean_p, re.IGNORECASE)
            if heading_match:
                current_section = heading_match.group(0).strip()
                
            if len(current_chunk + ' ' + clean_p) > chunk_size and len(current_chunk) > 0:
                chunks.append(_create_chunk(document, current_chunk, chunk_counter, current_section))
                chunk_counter += 1
                current_chunk = clean_p
            else:
                current_chunk = f"{current_chunk}\n\n{clean_p}" if current_chunk else clean_p
                
        if current_chunk.strip():
            chunks.append(_create_chunk(document, current_chunk, chunk_counter, current_section))
            
    elif strategy == 'sentence':
        sentences = re.findall(r'[^.!?]+[.!?]+', content) or [content]
        current_chunk = ''
        current_section = 'General'
        
        for sentence in sentences:
            trimmed = sentence.strip()
            sec_match = re.match(r'^(Section\s*\d+|Abstract|Conclusion|Methods|[A-Z][a-z0-9\s]{2,20}:)', trimmed)
            if sec_match:
                current_section = sec_match.group(0)
                
            if len(current_chunk + ' ' + trimmed) > chunk_size and len(current_chunk) > 0:
                chunks.append(_create_chunk(document, current_chunk, chunk_counter, current_section))
                chunk_counter += 1
                
                # Overlap
                words = current_chunk.split(' ')
                overlap_words = ' '.join(words[-max(1, chunk_overlap // 6):])
                current_chunk = f"{overlap_words} {trimmed}" if overlap_words else trimmed
            else:
                current_chunk = f"{current_chunk} {trimmed}" if current_chunk else trimmed
                
        if current_chunk.strip():
            chunks.append(_create_chunk(document, current_chunk, chunk_counter, current_section))
            
    else:
        # Fixed size chunking
        start = 0
        section = 'Overview'
        while start < len(content):
            end = min(start + chunk_size, len(content))
            if end < len(content):
                next_space = content.find(' ', end)
                if next_space != -1 and next_space - end < 30:
                    end = next_space
            chunk_text = content[start:end].strip()
            sec_match = re.search(r'(Section\s*\d+|Abstract|Section|[A-Z][a-z]+:)', chunk_text)
            if sec_match:
                section = sec_match.group(0)
            if chunk_text:
                chunks.append(_create_chunk(document, chunk_text, chunk_counter, section))
                chunk_counter += 1
            start += max(10, chunk_size - chunk_overlap)
            
    return chunks

def _create_chunk(document: dict, text: str, chunk_index: int, section_name: str) -> dict:
    tokens = tokenize_text(text)
    return {
        "id": f"{document['id']}-c{chunk_index}",
        "docId": document['id'],
        "docTitle": document.get('title', 'Untitled'),
        "section": section_name or "Main Content",
        "chunkIndex": chunk_index,
        "text": text,
        "tokens": tokens,
        "wordCount": len(text.split()),
        "tokenCount": len(tokens),
        "embeddingVector": None,
        "coordinates": {"x": 0, "y": 0}
    }

def build_vector_store(chunks: list) -> dict:
    if not chunks:
        return {"vocabulary": [], "vectorStore": [], "docFreq": {}}

    texts = [c['text'] for c in chunks]
    
    # Scikit-learn TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', max_features=300)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        vocabulary = vectorizer.get_feature_names_out().tolist()
        dense_vectors = tfidf_matrix.toarray()
    except Exception:
        # Fallback if text set is extremely small
        vocabulary = ["rag", "vector", "search", "learning", "model"]
        dense_vectors = np.random.rand(len(chunks), len(vocabulary))

    # Calculate 2D PCA projection for Canvas vector visualizer
    if dense_vectors.shape[0] >= 2 and dense_vectors.shape[1] >= 2:
        pca = PCA(n_components=2)
        coords_2d = pca.fit_transform(dense_vectors)
        # Scale to canvas boundaries (-220 to 220)
        max_val = np.max(np.abs(coords_2d)) or 1.0
        coords_2d = (coords_2d / max_val) * 220.0
    else:
        coords_2d = np.zeros((len(chunks), 2))

    updated_chunks = []
    for idx, chunk in enumerate(chunks):
        c_copy = dict(chunk)
        c_copy['embeddingVector'] = dense_vectors[idx].tolist()
        c_copy['coordinates'] = {
            "x": float(np.round(coords_2d[idx][0], 2)),
            "y": float(np.round(coords_2d[idx][1], 2))
        }
        updated_chunks.append(c_copy)

    return {
        "vocabulary": vocabulary,
        "vectorStore": updated_chunks
    }

def retrieve_context_for_query(query: str, vector_store_data: dict, top_k: int = 4) -> dict:
    start_time = time.time()
    vector_store = vector_store_data.get('vectorStore', [])
    vocabulary = vector_store_data.get('vocabulary', [])
    
    if not vector_store or not query.strip():
        return {"matches": [], "queryVector": [], "executionTimeMs": 0}

    query_tokens = tokenize_text(query)
    
    # Build query vector
    query_vec = np.zeros(len(vocabulary))
    for token in query_tokens:
        if token in vocabulary:
            idx = vocabulary.index(token)
            query_vec[idx] += 1.5

    q_norm = np.linalg.norm(query_vec)
    if q_norm > 0:
        query_vec = query_vec / q_norm

    matches = []
    for chunk in vector_store:
        c_vec = np.array(chunk.get('embeddingVector', []))
        if len(c_vec) == len(query_vec):
            c_norm = np.linalg.norm(c_vec)
            if c_norm > 0 and q_norm > 0:
                sim = float(np.dot(query_vec, c_vec) / (q_norm * c_norm))
            else:
                sim = 0.0
        else:
            sim = 0.0

        # Keyword match boost
        exact_matches = sum(1 for t in query_tokens if t in chunk['text'].lower())
        if exact_matches > 0:
            sim = min(0.99, sim + exact_matches * 0.08)

        chunk_res = dict(chunk)
        chunk_res['similarityScore'] = round(float(sim), 4)
        chunk_res['matchPercentage'] = min(99, int(round(sim * 100)))
        matches.append(chunk_res)

    matches.sort(key=lambda x: x['similarityScore'], reverse=True)
    exec_time_ms = int((time.time() - start_time) * 1000)

    return {
        "matches": matches[:top_k],
        "queryVector": query_vec.tolist(),
        "executionTimeMs": exec_time_ms,
        "totalEvaluatedChunks": len(vector_store)
    }
