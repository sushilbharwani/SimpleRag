import os
# all the imports DirectoryLoader,TextSplitter,Google Gemini Embedding and Generative
# FAISS as Vector Store Prompt Template Runnable and Output Parser
# Change: Use PyPDFDirectoryLoader
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# API Key Setup
load_dotenv()

# 1. Load ALL PDFs from a directory
# This automatically handles the looping and metadata (like source filename) for you
loader = PyPDFDirectoryLoader("data/medicalreport")
raw_docs = loader.load()

# 2. Chunking
# Keeping chunks large enough (1000 chars) to maintain medical context
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = text_splitter.split_documents(raw_docs)

# 3. Embed and Store
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 10}) 

# 4. The "Longitudinal" Trend Prompt
template = """You are a medical analyst reviewing a person's historical health data.
The context below contains segments from multiple lab reports.

CONTEXT:
{context}

QUESTION: {question}

ANALYSIS REQUIREMENTS:
1. Identify relevant health markers (Vitamin D, HbA1c, Cholesterol, etc.).
2. Present the values chronologically (from oldest to newest).
3. Summarize the trend: Is it improving, stable, or concerning?
4. Suggest 2-3 specific questions for the user to ask their doctor based on these trends.
"""
prompt = ChatPromptTemplate.from_template(template)

# 5. Initialize Gemini 3 Pro (Ideal for summarizing multiple docs)
model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)

# 6. Helper to keep track of which file the info came from
def format_docs(docs):
    return "\n\n".join(f"[{d.metadata['source']}]: {d.page_content}" for d in docs)

# 7. LCEL Chain need to understand this better
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | model | StrOutputParser()
)

# 8. Run
query = "Show me the trend of my vital markers over all available reports."
print(rag_chain.invoke(query))