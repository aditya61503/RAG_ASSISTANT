from langchain_community.document_loaders import TextLoader

data = TextLoader("example.txt").load()

docs = data.load()
print(docs)