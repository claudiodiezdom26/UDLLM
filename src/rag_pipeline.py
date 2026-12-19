"""
RAG Pipeline & Retrieval Engine
30-Day Hospital Readmission Predictive & Assistant System

Implements:
1. Semantic Section-Aware Chunker (90-120 words with 15-20 word overlap).
2. ChromaDB Vector Store Integration with per-patient metadata filtering.
3. Lightweight local vector index fallback (Cosine similarity space).
4. Corrective RAG (CRAG) components:
   - Context Grader Node (measures sufficiency & relevance).
   - Clinical Query Rewriter Node (expands medical acronyms and jargon).
"""

import os
import re
import math
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
NOTES_DIR = DATA_DIR / "clinical_notes"
GUIDELINES_DIR = DATA_DIR / "guidelines"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Check ChromaDB availability
try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False

# Check sentence-transformers / embedding availability
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class SemanticClinicalChunker:
    """
    Chunks medical notes by section headings (e.g. ## Hospital Course),
    splitting sections into 90-120 words with 15-20 word overlap.
    """
    def __init__(self, target_chunk_words=110, overlap_words=20):
        self.target_chunk_words = target_chunk_words
        self.overlap_words = overlap_words

    def chunk_document(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        chunks = []
        # Split by markdown style section headers (## Header or Title)
        section_pattern = r"(##\s+[^\n]+)"
        parts = re.split(section_pattern, text)
        
        current_section = "Header & Patient Info"
        
        i = 0
        while i < len(parts):
            part = parts[i].strip()
            if not part:
                i += 1
                continue
            
            if part.startswith("##"):
                current_section = part.replace("##", "").strip()
                i += 1
                if i < len(parts):
                    section_body = parts[i].strip()
                    chunks.extend(self._sub_chunk_section(section_body, current_section, metadata))
                    i += 1
            else:
                chunks.extend(self._sub_chunk_section(part, current_section, metadata))
                i += 1

        return chunks

    def _sub_chunk_section(self, text: str, section_name: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        words = text.split()
        if not words:
            return []

        section_chunks = []
        # If words fit nicely in one chunk
        if len(words) <= self.target_chunk_words:
            chunk_text = f"[{section_name}] " + " ".join(words)
            chunk_meta = dict(metadata)
            chunk_meta["section"] = section_name
            chunk_meta["word_count"] = len(words)
            section_chunks.append({"text": chunk_text, "metadata": chunk_meta})
            return section_chunks

        # Sliding window with overlap
        step = max(1, self.target_chunk_words - self.overlap_words)
        for start_idx in range(0, len(words), step):
            end_idx = min(start_idx + self.target_chunk_words, len(words))
            chunk_words = words[start_idx:end_idx]
            chunk_text = f"[{section_name}] " + " ".join(chunk_words)
            chunk_meta = dict(metadata)
            chunk_meta["section"] = section_name
            chunk_meta["word_count"] = len(chunk_words)
            section_chunks.append({"text": chunk_text, "metadata": chunk_meta})
            if end_idx >= len(words):
                break

        return section_chunks


class LocalVectorStore:
    """
    Lightweight, embedded cosine similarity vector store.
    Serves as persistent or in-memory vector store matching ChromaDB semantics.
    """
    def __init__(self, persistence_file: Path):
        self.persistence_file = persistence_file
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.ids: List[str] = []
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.vectors: List[Dict[int, float]] = []
        self.load()

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b[a-zA-Z0-9_\-\.]{2,}\b", text.lower())

    def add(self, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]]):
        # Upsert semantics: update existing IDs or remove stale chunks for updated doc_ids
        existing_index = {cid: idx for idx, cid in enumerate(self.ids)}
        for cid, doc, meta in zip(ids, documents, metadatas):
            if cid in existing_index:
                idx = existing_index[cid]
                self.documents[idx] = doc
                self.metadatas[idx] = meta
            else:
                existing_index[cid] = len(self.ids)
                self.ids.append(cid)
                self.documents.append(doc)
                self.metadatas.append(meta)
        self._recompute_vectors()
        self.save()

    def delete_by_doc_id(self, doc_id: str):
        keep = [
            (cid, doc, meta)
            for cid, doc, meta in zip(self.ids, self.documents, self.metadatas)
            if meta.get("doc_id") != doc_id
        ]
        if len(keep) != len(self.ids):
            self.ids = [x[0] for x in keep]
            self.documents = [x[1] for x in keep]
            self.metadatas = [x[2] for x in keep]
            self._recompute_vectors()
            self.save()

    def _recompute_vectors(self):
        # Build vocabulary & IDF
        doc_freq = {}
        tokenized_docs = [self._tokenize(doc) for doc in self.documents]
        num_docs = len(tokenized_docs)
        if num_docs == 0:
            return

        for tokens in tokenized_docs:
            seen = set(tokens)
            for t in seen:
                doc_freq[t] = doc_freq.get(t, 0) + 1

        self.vocab = {term: idx for idx, term in enumerate(doc_freq.keys())}
        self.idf = {term: math.log((num_docs + 1) / (count + 1)) + 1.0 for term, count in doc_freq.items()}

        self.vectors = []
        for tokens in tokenized_docs:
            vec = {}
            for t in tokens:
                idx = self.vocab[t]
                vec[idx] = vec.get(idx, 0.0) + 1.0
            # Apply TF-IDF and normalize
            norm = 0.0
            for idx, count in vec.items():
                term = list(self.vocab.keys())[list(self.vocab.values()).index(idx)]
                tfidf = (1.0 + math.log(count)) * self.idf[term]
                vec[idx] = tfidf
                norm += tfidf * tfidf
            norm = math.sqrt(norm) if norm > 0 else 1.0
            for idx in vec:
                vec[idx] /= norm
            self.vectors.append(vec)

    def query(self, query_text: str, n_results: int = 3, where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.refresh()
        query_tokens = self._tokenize(query_text)
        q_vec = {}
        for t in query_tokens:
            if t in self.vocab:
                idx = self.vocab[t]
                q_vec[idx] = q_vec.get(idx, 0.0) + 1.0
        
        # Normalize query vector
        norm = 0.0
        for idx, count in q_vec.items():
            term = list(self.vocab.keys())[list(self.vocab.values()).index(idx)]
            tfidf = (1.0 + math.log(count)) * self.idf.get(term, 1.0)
            q_vec[idx] = tfidf
            norm += tfidf * tfidf
        norm = math.sqrt(norm) if norm > 0 else 1.0
        for idx in q_vec:
            q_vec[idx] /= norm

        # Compute cosine similarities
        scores = []
        for i, doc_vec in enumerate(self.vectors):
            # Check metadata filter if supplied
            if where:
                match = True
                for k, v in where.items():
                    if self.metadatas[i].get(k) != v:
                        match = False
                        break
                if not match:
                    continue

            sim = 0.0
            for idx, q_val in q_vec.items():
                if idx in doc_vec:
                    sim += q_val * doc_vec[idx]
            scores.append((i, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:n_results]

        res_docs = [self.documents[i] for i, _ in top]
        res_metas = [self.metadatas[i] for i, _ in top]
        res_ids = [self.ids[i] for i, _ in top]
        res_dists = [round(1.0 - score, 4) for _, score in top]

        return {
            "ids": [res_ids],
            "documents": [res_docs],
            "metadatas": [res_metas],
            "distances": [res_dists]
        }

    def save(self):
        self.persistence_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.persistence_file, "w", encoding="utf-8") as f:
            json.dump({
                "ids": self.ids,
                "documents": self.documents,
                "metadatas": self.metadatas,
                "vocab": self.vocab,
                "idf": self.idf,
                "vectors": self.vectors
            }, f)
        self._mtime = self.persistence_file.stat().st_mtime_ns

    def refresh(self):
        """Reload the index if another instance (for example a fresh ingestion) rewrote the file."""
        try:
            if self.persistence_file.exists() and self.persistence_file.stat().st_mtime_ns != getattr(self, "_mtime", None):
                self.load()
        except OSError:
            pass

    def load(self):
        if self.persistence_file.exists():
            try:
                self._mtime = self.persistence_file.stat().st_mtime_ns
                with open(self.persistence_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.ids = data.get("ids", [])
                    self.documents = data.get("documents", [])
                    self.metadatas = data.get("metadatas", [])
                    self.vocab = data.get("vocab", {})
                    self.idf = data.get("idf", {})
                    # JSON dict keys are strings, convert back to int
                    self.vectors = [{int(k): v for k, v in vec.items()} for vec in data.get("vectors", [])]
            except Exception:
                pass


class ClinicalRAGPipeline:
    """
    Production RAG Pipeline managing document indexing, metadata search,
    and Corrective RAG (CRAG) routing.
    """
    def __init__(self):
        self.chunker = SemanticClinicalChunker(target_chunk_words=110, overlap_words=20)
        self.use_chroma = HAS_CHROMADB
        self.chroma_client = None
        self.collection = None
        self.local_store = LocalVectorStore(CHROMA_DIR / "local_store.json")
        self.doc_hashes: Dict[str, str] = {}
        self.hash_registry_file = CHROMA_DIR / "doc_hashes.json"
        self._load_hash_registry()

        if self.use_chroma:
            try:
                CHROMA_DIR.mkdir(parents=True, exist_ok=True)
                self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
                self.collection = self.chroma_client.get_or_create_collection(
                    name="hospital_readmission_rag",
                    metadata={"hnsw:space": "cosine"}
                )
            except Exception as e:
                print(f"ChromaDB initialization failed ({e}), using LocalVectorStore fallback.")
                self.use_chroma = False

    def _load_hash_registry(self):
        if self.hash_registry_file.exists():
            try:
                with open(self.hash_registry_file, "r", encoding="utf-8") as f:
                    self.doc_hashes = json.load(f)
            except Exception:
                self.doc_hashes = {}

    def _save_hash_registry(self):
        self.hash_registry_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.hash_registry_file, "w", encoding="utf-8") as f:
            json.dump(self.doc_hashes, f, indent=2)

    def validate_document(self, content: str, doc_id: str, patient_id: str, doc_type: str) -> Tuple[bool, str]:
        """Step 1 of Ingestion: Schema and content validation."""
        if not content or len(content.strip()) < 30:
            return False, f"Document '{doc_id}' rejected: empty or too short (<30 chars)."
        if not patient_id or (patient_id != "GLOBAL" and not re.match(r"^P\d{4}$", patient_id)):
            return False, f"Document '{doc_id}' rejected: invalid patient_id '{patient_id}'."
        if doc_type not in ("discharge_summary", "clinical_guideline"):
            return False, f"Document '{doc_id}' rejected: unsupported doc_type '{doc_type}'."
        return True, "valid"

    def preprocess_and_deduplicate(self, doc_id: str, content: str) -> Tuple[str, str, bool]:
        """
        Step 2 of Ingestion: PHI Safe Harbor masking, text normalization, and SHA-256 deduplication.
        Returns (cleaned_text, sha256_hash, is_unchanged_duplicate).
        """
        # Mask potential SSNs, phone numbers, or emails (HIPAA Safe Harbor safeguard)
        cleaned = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED-SSN]", content)
        cleaned = re.sub(r"\b\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b", "[REDACTED-PHONE]", cleaned)
        cleaned = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED-EMAIL]", cleaned)
        cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()

        content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        is_duplicate = self.doc_hashes.get(doc_id) == content_hash
        return cleaned, content_hash, is_duplicate

    def ingest_document(self, doc_id: str, patient_id: str, doc_type: str, content: str, force: bool = False) -> Dict[str, Any]:
        """
        Full incremental ingestion pipeline for new or updated clinical documents:
        Validate -> Preprocess & PHI Mask -> SHA-256 Deduplicate -> Semantic Chunk -> Embed & Index (Upsert).
        """
        is_valid, reason = self.validate_document(content, doc_id, patient_id, doc_type)
        if not is_valid:
            return {"status": "rejected", "doc_id": doc_id, "reason": reason, "chunks_indexed": 0}

        cleaned, content_hash, is_duplicate = self.preprocess_and_deduplicate(doc_id, content)
        if is_duplicate and not force:
            return {"status": "skipped_duplicate", "doc_id": doc_id, "hash": content_hash, "chunks_indexed": 0}

        # Remove stale chunks if document was updated
        if doc_id in self.doc_hashes:
            if self.use_chroma and self.collection is not None:
                try:
                    self.collection.delete(where={"doc_id": doc_id})
                except Exception:
                    pass
            else:
                self.local_store.delete_by_doc_id(doc_id)

        metadata = {
            "doc_id": doc_id,
            "patient_id": patient_id,
            "doc_type": doc_type,
            "content_hash": content_hash[:12]
        }
        chunks = self.chunker.chunk_document(cleaned, metadata)
        if not chunks:
            return {"status": "rejected", "doc_id": doc_id, "reason": "No chunks produced", "chunks_indexed": 0}

        ids = [f"chunk_{i}_{doc_id}" for i in range(len(chunks))]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        if self.use_chroma and self.collection is not None:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        else:
            self.local_store.add(ids=ids, documents=documents, metadatas=metadatas)

        self.doc_hashes[doc_id] = content_hash
        self._save_hash_registry()
        return {"status": "indexed", "doc_id": doc_id, "hash": content_hash[:12], "chunks_indexed": len(chunks)}

    def ingest_all(self):
        """
        Parses all patient discharge notes and clinical guidelines,
        validates, deduplicates, chunks semantically, and indexes them.
        """
        all_chunks = []
        ids = []

        # 1. Ingest Clinical Notes
        if NOTES_DIR.exists():
            for note_path in sorted(NOTES_DIR.glob("*_discharge_summary.txt")):
                pid = note_path.name.split("_")[0]
                with open(note_path, "r", encoding="utf-8") as f:
                    content = f.read()
                is_valid, _ = self.validate_document(content, note_path.stem, pid, "discharge_summary")
                if not is_valid:
                    continue
                cleaned, content_hash, _ = self.preprocess_and_deduplicate(note_path.stem, content)
                self.doc_hashes[note_path.stem] = content_hash
                metadata = {
                    "doc_id": note_path.stem,
                    "patient_id": pid,
                    "doc_type": "discharge_summary",
                    "content_hash": content_hash[:12]
                }
                chunks = self.chunker.chunk_document(cleaned, metadata)
                for idx, ch in enumerate(chunks):
                    ids.append(f"chunk_{idx}_{note_path.stem}")
                    all_chunks.append(ch)

        # 2. Ingest Guidelines
        if GUIDELINES_DIR.exists():
            for g_path in sorted(GUIDELINES_DIR.glob("*.txt")):
                with open(g_path, "r", encoding="utf-8") as f:
                    content = f.read()
                is_valid, _ = self.validate_document(content, g_path.stem, "GLOBAL", "clinical_guideline")
                if not is_valid:
                    continue
                cleaned, content_hash, _ = self.preprocess_and_deduplicate(g_path.stem, content)
                self.doc_hashes[g_path.stem] = content_hash
                metadata = {
                    "doc_id": g_path.stem,
                    "patient_id": "GLOBAL",
                    "doc_type": "clinical_guideline",
                    "content_hash": content_hash[:12]
                }
                chunks = self.chunker.chunk_document(cleaned, metadata)
                for idx, ch in enumerate(chunks):
                    ids.append(f"chunk_{idx}_{g_path.stem}")
                    all_chunks.append(ch)

        if not all_chunks:
            print("No documents found to ingest. Ensure data generation has run.")
            return 0

        documents = [c["text"] for c in all_chunks]
        metadatas = [c["metadata"] for c in all_chunks]

        if self.use_chroma and self.chroma_client is not None:
            # Reset collection so full re-ingestion never leaves stale/duplicate chunks
            try:
                self.chroma_client.delete_collection(name="hospital_readmission_rag")
            except Exception:
                pass
            self.collection = self.chroma_client.get_or_create_collection(
                name="hospital_readmission_rag",
                metadata={"hnsw:space": "cosine"}
            )
            batch_size = 100
            for i in range(0, len(ids), batch_size):
                end = min(i + batch_size, len(ids))
                self.collection.upsert(
                    ids=ids[i:end],
                    documents=documents[i:end],
                    metadatas=metadatas[i:end]
                )
        else:
            self.local_store.ids = []
            self.local_store.documents = []
            self.local_store.metadatas = []
            self.local_store.add(ids=ids, documents=documents, metadatas=metadatas)

        self._save_hash_registry()
        print(f"Successfully indexed {len(all_chunks)} semantic chunks into Vector Store.")
        return len(all_chunks)

    def query_clinical_notes(self, patient_id: str, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Metadata-filtered search across a specific patient's discharge notes.
        """
        results = []
        where_filter = {"patient_id": patient_id}

        if self.use_chroma and self.collection is not None:
            try:
                res = self.collection.query(
                    query_texts=[query],
                    n_results=top_k,
                    where=where_filter
                )
                if res and res["documents"] and res["documents"][0]:
                    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                        results.append({
                            "text": doc,
                            "metadata": meta,
                            "similarity_score": round(1.0 - dist, 4)
                        })
                return results
            except Exception:
                pass

        # Fallback to local store
        res = self.local_store.query(query, n_results=top_k, where=where_filter)
        if res and res["documents"] and res["documents"][0]:
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                results.append({
                    "text": doc,
                    "metadata": meta,
                    "similarity_score": round(1.0 - dist, 4)
                })
        return results

    def query_guidelines(self, topic: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """
        Search evidence-based clinical guidelines.
        """
        results = []
        where_filter = {"doc_type": "clinical_guideline"}

        if self.use_chroma and self.collection is not None:
            try:
                res = self.collection.query(
                    query_texts=[topic],
                    n_results=top_k,
                    where=where_filter
                )
                if res and res["documents"] and res["documents"][0]:
                    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                        results.append({
                            "text": doc,
                            "metadata": meta,
                            "similarity_score": round(1.0 - dist, 4)
                        })
                return results
            except Exception:
                pass

        res = self.local_store.query(topic, n_results=top_k, where=where_filter)
        if res and res["documents"] and res["documents"][0]:
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                results.append({
                    "text": doc,
                    "metadata": meta,
                    "similarity_score": round(1.0 - dist, 4)
                })
        return results

    # ==========================================
    # Corrective RAG (CRAG) Nodes
    # ==========================================

    def grade_retrieved_context(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        CRAG Grader Node: Evaluates if retrieved chunks contain sufficient evidence.
        Score from 0.0 to 1.0.
        """
        if not retrieved_chunks:
            return {"grade": "insufficient", "confidence": 0.0, "reason": "No relevant documents found."}

        # Key medical query terms
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())
        combined_text = " ".join([c["text"].lower() for c in retrieved_chunks])
        
        matches = sum(1 for t in tokens if t in combined_text)
        overlap_ratio = matches / len(tokens) if tokens else 0.0

        if overlap_ratio >= 0.50:
            return {"grade": "sufficient", "confidence": round(overlap_ratio, 2), "reason": "High semantic overlap with clinical query."}
        elif overlap_ratio >= 0.25:
            return {"grade": "partial", "confidence": round(overlap_ratio, 2), "reason": "Partial evidence, query expansion recommended."}
        else:
            return {"grade": "insufficient", "confidence": round(overlap_ratio, 2), "reason": "Retrieved context does not directly address clinical inquiry."}

    def rewrite_query(self, query: str) -> str:
        """
        CRAG Query Rewriter Node: Expands clinical acronyms and standardizes medical query phrasing.
        """
        acronym_map = {
            "chf": "congestive heart failure ejection fraction fluid overload",
            "copd": "chronic obstructive pulmonary disease exacerbation inhaler steroids",
            "dm": "type 2 diabetes mellitus hyperglycemia glucose insulin",
            "htn": "hypertension blood pressure lisinopril",
            "ed": "emergency department acute hospital admission",
            "cr": "creatinine renal failure kidney function BUN",
            "meds": "discharge medications polypharmacy reconciliation adherence",
            "aki": "acute kidney injury renal impairment creatinine clearance",
            "hgb": "hemoglobin anemia blood transfusion",
            "followup": "outpatient clinic follow-up red flags monitoring"
        }
        rewritten = query.lower()
        for acr, expansion in acronym_map.items():
            pattern = rf"\b{acr}\b"
            if re.search(pattern, rewritten):
                rewritten = re.sub(pattern, f"{acr} ({expansion})", rewritten)
        return rewritten

if __name__ == "__main__":
    pipeline = ClinicalRAGPipeline()
    pipeline.ingest_all()
    sample_notes = pipeline.query_clinical_notes("P1001", "What were the discharge medications?")
    print(f"\nRetrieved {len(sample_notes)} notes for P1001:")
    for note in sample_notes:
        print(f"- [{note['metadata']['section']}] (Score: {note['similarity_score']}): {note['text'][:120]}...")
