import os # imports python built in operating system

# this creates a LangChain Document Object manually
from langchain_core.documents import Document

# this will handle the recursive character chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

# this connects the ollama embeddings and chat model
from langchain_ollama import OllamaEmbeddings, ChatOllama

# this will hold the embeddings
from langchain_chroma import Chroma

# this creates the prompt template that will be sent to the LLM
from langchain_core.prompts import ChatPromptTemplate


DATA_FILENAME = "data.txt"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
RETRIEVAL_K = 6
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# this gets the folder where this python file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# this creates the full path to data.txt so Python can find it
data_path = os.path.join(BASE_DIR, DATA_FILENAME)

# this opens the data.txt file and reads all of the text inside it
with open(data_path, "r", encoding="utf-8") as file:
    text = file.read()

# this checks if data.txt is empty before continuing
if not text.strip():
    raise ValueError(f"{DATA_FILENAME} is empty. Add text to {DATA_FILENAME} before running the program.")

# this puts the text file content into a Document Object so it can be split into chunks
docs = [
    Document(page_content=text, metadata={"source": DATA_FILENAME})
]




# this sets the chunk configuration into chunks of 1000 characters or under with a 150 character overlap
text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

# this will take the Document Object and split it into chunks based on the configuration set above
chunks = text_splitter.split_documents(docs)

# this prints the number of chunks so we know the chunking step worked
print(f"Chunks created: {len(chunks)}")




# the ollama embeddings model is connected
embed = OllamaEmbeddings(model=EMBEDDING_MODEL)

# this tests if the embedding model is actually working before creating the vector store
test_embedding = embed.embed_query("test")

# this prints the embedding size so we know Ollama returned a real vector
print(f"Embedding size: {len(test_embedding)}")

# this checks if the embedding model failed
if len(test_embedding) == 0:
    raise ValueError(f"The embedding model returned nothing. Run: ollama pull {EMBEDDING_MODEL}")




# this will create a vector store to hold the embeddings and feeds the chunks into Ollama to be turned into vectors
vectorS = Chroma.from_documents(
    documents=chunks,
    embedding=embed
)




# this tells the vector store to act as a search engine and pull the top 6 matching text blocks
retriever = vectorS.as_retriever(search_kwargs={"k": RETRIEVAL_K})




# this connects the local llama3.2 brain to our script and sets its creativity to 1
llm = ChatOllama(model=LLM_MODEL, temperature=1)




# this writes out the strict rules forcing the LLM to answer from the data text
# the LLM should explain and summarize the context, not just copy exact wording
prompt = ChatPromptTemplate.from_template("""
You are a helpful RAG assistant.

Use ONLY the provided context to answer the user's question.

Your job is to create a clear, useful answer based on the context.
Do not just repeat one sentence from the context.
Do not use outside knowledge.
If the question has a typo, infer the intended meaning.

If the context does not contain enough information, say:
"I cannot find that in my documents."

Context:
{context}

Question:
{question}

Answer in a clear paragraph or bullet points:
""")




# this prints a message in the console letting you know the system is ready to use
print("\n Type 'exit' to quit.")

while True:

    # this prompts you to type your question directly into the console
    query = input("\nAsk a question : ")

    # this checks if you typed exit and closes down the loop if you did
    if query.lower() == "exit":
        print("Goodbye!")
        break

    # this skips over blank entries so the system doesn't try to look up an empty space
    if not query.strip():
        continue

    # this gives a status update in the console while the AI reads through your text blocks
    print("thinking...")

    # this sends the user's question to the retriever
    relevant_docs = retriever.invoke(query)

    # this combines the retrieved chunks into one big context section
    context = "\n\n".join(doc.page_content for doc in relevant_docs)


    # this puts the retrieved context and the user's question into the prompt template
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # this sends the final prompt to the local Ollama model
    response = llm.invoke(final_prompt)

    # this prints out the strict factual response pulled from your text file
    print(response.content)
    print("-" * 25)