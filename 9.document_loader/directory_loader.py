from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader


loader = DirectoryLoader(
    path='9.document_loader/data',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

# docs = loader.load()

# for document in docs:
#     print(document.metadata)



## lazy_load() is used for a lots of file
docs = loader.lazy_load()

for document in docs:
    print(document.metadata)




# print(len(docs))
# print(docs[52].page_content)
# print(docs[52].metadata)