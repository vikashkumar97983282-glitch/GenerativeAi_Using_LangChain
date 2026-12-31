from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('../9.document_loader/data/Talent_Talk.pdf')

docs = loader.load()

# text = """
# LangChain is a framework for developing applications powered by
# language models. It provides tools for document loading, text splitting,
# embeddings, vector databases, and retrieval.
# """

splitter = CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator=''
)

result = splitter.split_documents(docs)

print(result[0].page_content)