from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()
embedding_model = MistralAIEmbeddings(model="mistral-embed")

vectorstore=Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
)

llm=ChatMistralAI(model = "mistral-small-2506")

prompt=ChatPromptTemplate.from_messages(
    [
        ("system", """You are a helpful assistant that answers questions based on the provided context.
         if the abswer is not contained within the context, say you don't know."""),

        ("human","""context: {context}
         question: {question}""")
    ]
)

print("Rag system created successfully")

print ("press 0 to exit")

while True:
    query=input("You: ")
    if query == "0":
        break

    docs=retriever.invoke(query)

    context="\n\n".join([
        doc.page_content for doc in docs 
    ])


    final_prompt=prompt.invoke({
        "context": context,
        "question": query
    })

    response=llm.invoke(final_prompt)
    print(f"\nAI_Assistant: {response.content}")
