import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# API Key Setup
load_dotenv()

# 1. Load and Chunk
loader = TextLoader("data/policy.txt")
docs = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(loader.load())

# 2. Embed and Store
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# 3. Define the Prompt Template
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# 4. Initialize Gemini
model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)

# 5. The LCEL Chain (The "Pipe" Workflow)
# Helper function to format docs for the prompt while keeping the objects for tracking
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 5. The LCEL Chain with Source Tracking
# We use RunnableParallel to carry both the 'context' (docs) and the 'question'
rag_chain_from_docs = (
    RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
    | prompt
    | model
    | StrOutputParser()
)

rag_chain_with_sources = RunnableParallel(
    {"context": retriever, "question": RunnablePassthrough()}
).assign(answer=rag_chain_from_docs)

# 6. Run and Inspect
query = "What is our refund policy?"
result = rag_chain_with_sources.invoke(query)

print(f"ANSWER: {result['answer']}\n")
print("SOURCES USED:")
for i, doc in enumerate(result['context']):
    print(f"Source {i+1}: {doc.metadata.get('source', 'Unknown')} (Content snippet: {doc.page_content[:50]}...)")