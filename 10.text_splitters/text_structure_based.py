from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# loader = PyPDFLoader('9.document_loader/data/Talent_Talk.pdf')

# docs = loader.load()

text = """
LangChain is a framework for developing applications powered by
language models. It provides tools for document loading, text splitting,
embeddings, vector databases, and retrieval.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
)

chunk = splitter.split_text(text)

print(chunk)
print(len(chunk))