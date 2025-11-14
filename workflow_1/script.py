from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

import os

embeddings = OllamaEmbeddings(model="mxbai-embed-large")
model = init_chat_model("ollama:llama3.2", temperature=0.1)
model_analytics = init_chat_model("ollama:deepseek-r1", temperature=0.1)


vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory="./workflow_1_db",  
)

file_path = "./data/mckinsey-technology.pdf"
if not os.path.exists(file_path):
    print("❌ File not found:", os.path.abspath(file_path))
else:
    print("✅ File found!")
    
if not os.path.exists("./workflow_1_db"):
    loader = PyPDFLoader(file_path)

    docs = loader.load()

    print(len(docs))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,  
        add_start_index=True,  
    )
    all_splits = text_splitter.split_documents(docs)

    print(f"Split the report into {len(all_splits)} sub-documents.")

    document_ids = vector_store.add_documents(documents=all_splits)

    print(f"Added {len(document_ids)} documents to the vector store.")

print("✅ Vector store created at ./workflow_1_db")

ANALYTICAL_AGENT_PROMPT = (
    "You are an data analytics assistant "
    "you get relevant data from trends report "
    "you convert it itro isights and analytics "
    "you aswer the user questions based on the insights and analytics"
)

analytics_agent = create_agent(
    model,
    system_prompt=ANALYTICAL_AGENT_PROMPT,
)

@tool
def analytical_agent(request: str) -> str:
    """ A model Tool that is used to aswer better analytical questions
    """
    result = analytics_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text


NORMAL_AGENT_PROMPT = (
    "You are a trends observing assistant "
    "you get relevant data from trends report "
    "you aswer the user questions based on your data observatios"
)

normal_agent_answer = create_agent(
    model,
    system_prompt=NORMAL_AGENT_PROMPT,
)

@tool
def normal_agent(request: str) -> str:
    """ A model Tool that is used to aswer better normal questions
    """
    result = normal_agent_answer.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text

@tool("generate multiple variations of the query")
def expand_query_with_llm(query: str) -> list[str]:
    """Generate multiple variations of the query for better retrieval"""
    
    response = model.invoke(
        [
            {
                "role": "system",
                "content": (
                    "You are a query writing assistant. "
                    "Generate 3 different versions of this search query to improve retrieval."
                    "Make them semantically similar but use different wording."
                    "Return only the 3 queries, one per line, without numbering or explanation."
                ),
            },
            {"role": "user", "content": query},
        ]
    )
    
    # Split into individual queries
    expanded_queries = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
    return [query] + expanded_queries 

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information from the kowledge base (vector store) to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

tools = [retrieve_context, expand_query_with_llm, normal_agent, analytical_agent]

prompt = (
    "You have access to a tool that retrieves context from a technology treds report. "
    "Use the query variatios writing tool to create multiple variations to the the user query it to help with retrieval."
    "Use the retrieval tool to extract kowledge to help answer user queries."
    "Use the the appropriate model to answer the user query based on the retrieved context."
)

agent = create_agent(model, tools, system_prompt=prompt)

# query = (
#     "What is the most popular trend in 2025?\n\n"
#     "Once you get the answer, look up common extensions of that method."
# )

# for event in agent.stream(
#     {"messages": [{"role": "user", "content": query}]},
#     stream_mode="values",
# ):
#     event["messages"][-1].pretty_print()