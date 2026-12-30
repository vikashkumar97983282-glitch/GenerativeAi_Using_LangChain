from langchain_community.document_loaders import CSVLoader

path = "9.document_loader/data/IPL.csv"

loader = CSVLoader(file_path=path)

docs = loader.load()

print(len(docs))
print(docs[0])