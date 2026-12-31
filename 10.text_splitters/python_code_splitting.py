from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

text = """
class TextSplitterDemo:

    def __init__(self, chunk_size=100, chunk_overlap=20):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def split_text(self, text):
        chunks = self.text_splitter.split_text(text)
        return chunks

    def display_chunks(self, chunks):
        print(f"Total Chunks: {len(chunks)}")
        print("=" * 60)

        for i, chunk in enumerate(chunks, start=1):
            print(f"\nChunk {i}")
            print("-" * 60)
            print(chunk)
            print(f"Length: {len(chunk)}")


# Create object
splitter = TextSplitterDemo(
    chunk_size=100,
    chunk_overlap=20
)
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=0
)

chunks = splitter.split_text(text)

print(len(chunks))
print(chunks[1])
