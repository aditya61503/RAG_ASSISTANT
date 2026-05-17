from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(page_content="Artificial intelligence enables machines to mimic human cognitive decision processes",metadata={"source":"AI_book"}),
    Document(page_content="Pandas are used in Data Analysis in Python",metadata={"source":"DataScience_book"}),
    Document(page_content="Deep learning uses neural networks with many layers for complex pattern recognition",metadata={"source":"DL_book"})
]

embedding_model = MistralAIEmbeddings(model="mistral-embed")

vectorstore=Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

result = vectorstore.similarity_search("What is used in data analysis?",k=2)

for r in result:
    print(r.page_content)

retriver = vectorstore.as_retriever()

docs = retriver.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)