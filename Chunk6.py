import os
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq



load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

SYSTEM_PROMPT = (
    "Answer using only the context provided. "
    "If the answer is not in the context, say 'I don't have that information.'"
)



def overlapping_chunks(text, n=3, overlap=1):
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    step = n - overlap
    chunks = []

    for i in range(0, len(sentences), step):
        group = sentences[i:i + n]
        if group:
            chunks.append(". ".join(group) + ".")

    return chunks


def load_and_index(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = overlapping_chunks(text, n=3, overlap=1)

    client_db = chromadb.Client()

    # Reset collection
    try:
        client_db.delete_collection("interactive_rag")
    except:
        pass

    collection = client_db.create_collection("interactive_rag")

    collection.add(
        documents=chunks,
        embeddings=embed_model.encode(chunks).tolist(),
        ids=[f"c_{i}" for i in range(len(chunks))],
    )

    return collection, len(chunks)


def ask(question, collection):
    results = collection.query(
        query_embeddings=embed_model.encode([question]).tolist(),
        n_results=3,
    )

    used_chunks = results["documents"][0]

    context = "\n\n".join(f"- {c}" for c in used_chunks)

    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",  # fast + cheap
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content.strip()

    return answer, used_chunks



# FIX: robust path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, "knowledge.txt")

collection, total_chunks = load_and_index(FILE_PATH)

print(f"Loaded knowledge.txt — {total_chunks} chunks indexed.\n")
print("Ask questions. Type 'quit' to exit.\n")

while True:
    question = input("Q: ").strip()

    if not question:
        continue

    if question.lower() == "quit":
        break

    answer, sources = ask(question, collection)

    print(f"\nA: {answer}\n")

    print("Sources:")
    for i, source in enumerate(sources, 1):
        print(f"[{i}] {source[:120]}...")

    print("\n" + "-" * 50 + "\n")