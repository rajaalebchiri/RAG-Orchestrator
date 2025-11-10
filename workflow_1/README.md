## Workflow 1: LangChain Basic

This workflow demonstrates a **core Retrieval-Augmented Generation (RAG) pipeline** using LangChain and Ollama LLMs.  
It is designed to show a minimal but professional setup for document-based question answering.

### Steps

1. **User Query**  
   - Accepts input from the user.

2. **Create Multiple Variations**  
   - Uses `expand_query_with_llm` to generate semantically similar queries to improve retrieval.

3. **Vector Store Retrieval**  
   - Retrieves top-k relevant documents from Chroma vector store, embedding-based search.

4. **Prompt Template Construction**  
   - Combines retrieved documents with system prompts for the agents.

5. **Task Type Detection**  
   - Chooses between `normal_agent` (general trends) and `analytical_agent` (data analytics).

6. **Model Selection (LLM)**  
   - Routes the prompt to the appropriate Ollama agent.

7. **Result Output + Store Embeddings**  
   - Returns the answer and optionally stores new embeddings for future queries.

### Tools Used

- `OllamaEmbeddings` for semantic embeddings.
- `Chroma` for vector storage.
- `PyPDFLoader` + `RecursiveCharacterTextSplitter` for PDF preprocessing.
- LangChain `create_agent` and `@tool` for agent orchestration.

### Diagram

[User Query]
     │
     ▼
[Create Multiple Variations]
     │
     ▼
[Vector Store Retrieval]
     │
     ▼
[Prompt Template Construction]
     │
     ▼
[Task Type Detection]
     │
     ▼
[Model Selection (LLM)]
     │
     ▼
[Result Output + Store Embeddings]