import os
# Change 1: Use PyPDFLoader instead of TextLoader
from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# API Key Setup
load_dotenv()
# 1. Load the PDF
# PyPDFLoader automatically extracts text page-by-page
loader = PyPDFLoader("data/report.pdf")
raw_docs = loader.load()

# 2. Chunking
# RecursiveCharacterTextSplitter keeps metadata (like page numbers) in every chunk
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs = text_splitter.split_documents(raw_docs)

# 3. Embed and Store (Feb 2026 Stable IDs)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# ... [The rest of the LCEL Chain logic remains identical] ...

# 4. Helper and Chain
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)

template = """
You are a medical assistant specialized in interpreting health reports.

CONTEXT FROM HEALTH REPORT:
{context}

USER QUESTION: 
{question}

INSTRUCTIONS:
1. First, summarize the specific findings from the health report provided in the context.
2. Second, compare these findings against standard clinical guidelines (your internal medical knowledge).
3. Third, explain what these risks usually mean in a general medical sense.
4. IMPORTANT: Always state that this is an AI analysis and not a substitute for a professional medical consultation. Suggest specific questions the user should ask their doctor.
"""
prompt = ChatPromptTemplate.from_template(template)

rag_chain = (
    RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
    | prompt | model | StrOutputParser()
)

chain_with_sources = RunnableParallel(
    {"context": retriever, "question": RunnablePassthrough()}
).assign(answer=rag_chain)

# 5. Run and See Page Numbers
query = "what all health risks this person has, what are some suggestions based on this report?"
result = chain_with_sources.invoke(query)

print(f"ANSWER:\n{result['answer']}\n")
print("-" * 30)
for doc in result['context']:
    # PDF metadata includes 'page' (starts at 0)
    page_num = doc.metadata.get('page') + 1 
    print(f"Source: {doc.metadata.get('source')} (Page {page_num})")