from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-m3")

text = "What is Qdrant?"
embedding = model.encode(text)

print(len(embedding))

