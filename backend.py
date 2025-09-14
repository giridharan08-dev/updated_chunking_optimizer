import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np
import time
from datetime import datetime

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# -------------------------
# CSV Load & Preview
# -------------------------
def load_csv(uploaded_file):
    return pd.read_csv(uploaded_file)

def preview_data(df, n=5):
    return df.sample(min(n, len(df)))

# -------------------------
# Layer 1 Preprocessing
# -------------------------
def layer1_preprocessing(df):
    df = df.copy()

    # Remove HTML tags
    df = df.map(lambda x: re.sub(r"<.*?>", "", str(x)) if isinstance(x, str) else x)

    # Lowercase + strip
    df = df.map(lambda x: str(x).lower().strip() if isinstance(x, str) else x)

    # Rename empty columns
    df.columns = [c if c.strip() != "" else "empty_column" for c in df.columns]

    return df

# -------------------------
# Layer 2 Preprocessing
# -------------------------
def handle_missing_values(df, fill_value):
    return df.fillna(fill_value)

def handle_duplicates(df, action):
    if action == "drop":
        return df.drop_duplicates()
    return df

def normalize_text(df, apply_stemming, apply_lemmatization, remove_stopwords):
    df = df.copy()
    ps = PorterStemmer()
    lm = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))

    for col in df.select_dtypes(include="object").columns:
        new_col = []
        for val in df[col].astype(str):
            words = val.split()
            if remove_stopwords:
                words = [w for w in words if w not in stop_words]
            if apply_stemming:
                words = [ps.stem(w) for w in words]
            if apply_lemmatization:
                words = [lm.lemmatize(w) for w in words]
            new_col.append(" ".join(words))
        df[col] = new_col
    return df

def generate_metadata_report(df):
    report = {}
    text_cols = df.select_dtypes(include="object").columns.tolist()
    num_cols = df.select_dtypes(include="number").columns.tolist()
    report["text_columns"] = {c: {"rows": len(df)} for c in text_cols}
    report["numeric_columns"] = {
        c: {
            "min": float(df[c].min()) if not df[c].isnull().all() else None,
            "max": float(df[c].max()) if not df[c].isnull().all() else None,
            "mean": float(df[c].mean()) if not df[c].isnull().all() else None,
            "nulls": int(df[c].isnull().sum()),
        }
        for c in num_cols
    }
    report["processed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return report

# -------------------------
# DType
# -------------------------
def change_dtype(df, column, target):
    try:
        if target == "str":
            df[column] = df[column].astype(str)
        elif target == "int":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
        elif target == "float":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
        elif target == "datetime":
            df[column] = pd.to_datetime(df[column], errors="coerce")
        return df, None
    except Exception as e:
        return df, str(e)

# -------------------------
# Semantic Compression (used in semantic+recursive)
# -------------------------
def semantic_compression(df: pd.DataFrame):
    compressed_rows = []
    for _, row in df.iterrows():
        try:
            if "Description" in row.index and "Country" in row.index:
                description = str(row.get("Description", "item"))
                country = str(row.get("Country", "Unknown"))
                date = str(row.get("InvoiceDate", ""))
                qty = str(row.get("Quantity", ""))
                price = str(row.get("UnitPrice", ""))
                compressed = f"{description} sold in {country} on {date}, qty {qty}, price ${price}"
            else:
                pieces = [f"{c}:{str(v)[:30]}" for c, v in row.items()]
                compressed = "; ".join(pieces)
        except Exception:
            compressed = "record"
        compressed_rows.append(compressed)
    return compressed_rows

# -------------------------
# Chunking Methods
# -------------------------
def fixed_size_chunking_from_df(df, chunk_size=400, overlap=50):
    text = "\n".join(df.astype(str).apply(lambda row: " | ".join(row.values), axis=1))
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)

def recursive_chunk(df, chunk_size=400, overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    
    # Convert each row into key:value format
    texts = df.astype(str).apply(
        lambda row: ", ".join([f"{col}:{val}" for col, val in row.items()]),
        axis=1
    ).tolist()
    
    return splitter.split_text("\n".join(texts))

def semantic_recursive_chunk(df: pd.DataFrame, chunk_size: int = 400, overlap: int = 50):
    compressed_rows = semantic_compression(df)
    text = "\n".join(compressed_rows)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = splitter.split_text(text)
    return chunks

def semantic_chunking(df, threshold=0.7):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = df.astype(str).apply(lambda row: " | ".join(row.values), axis=1).tolist()
    embeddings = model.encode(texts)
    chunks = []
    current_chunk = [texts[0]]
    for i in range(1, len(texts)):
        sim = np.dot(embeddings[i], embeddings[i-1]) / (
            np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i-1])
        )
        if sim < threshold:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
        current_chunk.append(texts[i])
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def agentic_ai_chunking(df):
    """Agentic AI-style semantic chunking that uses embeddings directly without size/overlap."""
    embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    semantic_chunker = SemanticChunker(embed_model, breakpoint_threshold_type="percentile")
    texts = df.astype(str).apply(lambda row: " | ".join(row.values), axis=1).tolist()
    semantic_chunks = semantic_chunker.create_documents(texts)
    return [doc.page_content for doc in semantic_chunks]

# -------------------------
# Metadata for Chunks
# -------------------------
def build_row_metadatas(df):
    return df.to_dict(orient="records")

# -------------------------
# Embedding + Storage
# -------------------------
def embed_and_store(chunks, model_name="all-MiniLM-L6-v2", metadatas=None):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, batch_size=64, show_progress_bar=True)

    client = chromadb.Client()

    # ✅ Fix: clear existing collection if already exists
    try:
        client.delete_collection("temp_collection")
    except:
        pass
    collection = client.create_collection("temp_collection")

    ids = [str(i) for i in range(len(chunks))]
    emb_lists = [list(map(float, e)) for e in embeddings]

    if metadatas and len(metadatas) == len(chunks):
        collection.add(ids=ids, documents=chunks, embeddings=emb_lists, metadatas=metadatas)
    else:
        collection.add(ids=ids, documents=chunks, embeddings=emb_lists)

    return collection, model

# -------------------------
# Retrieval
# -------------------------
def search_query(collection, model, query, k):
    q_emb = model.encode([query])
    return collection.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )