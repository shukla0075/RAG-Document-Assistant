# Import all the necessary libraries to make our app work.
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms import LlamaCpp
from langchain.chains import RetrievalQA
import os

# --- 1. Configuration and Setup ---
# Here, you can specify which models to use. If you download a new model,
# you'll just need to update the MODEL_PATH.

# Path to the locally downloaded AI model.
MODEL_PATH = "./models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
# The name of the model used to create embeddings (numerical representations of text).
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- 2. Load the AI Models (Once at Startup for Speed!) ---
# We load our models here, once, when the application starts.
# This makes the app a bit slower to launch, but much faster to use later.

def load_llm():
    """Loads the Language Model that will be used to answer questions."""
    llm = LlamaCpp(
        model_path=MODEL_PATH,
        # This is the secret to making the LLM run fast on a Mac's GPU.
        # It offloads a specific number of the model's layers to the GPU.
        # A value of 35 is a good starting point for 7B models on Apple Silicon.
        n_gpu_layers=35,
        n_batch=512,  # The number of tokens to process in a single batch.
        n_ctx=4096,   # The maximum context size the model can handle.
        verbose=False,# Set to True to see more detailed logs from the model.
    )
    return llm

def load_embedding_model():
    """Loads the model that creates embeddings for our documents."""
    embeddings = SentenceTransformerEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        # This tells the model to use the Mac's GPU (Metal Performance Shaders),
        # which is much faster for this kind of task than the CPU.
        model_kwargs={'device': 'mps'}
    )
    return embeddings

# Let the user know that the models are loading, as this can take a moment.
print("Loading models... This may take a moment.")
llm = load_llm()
embedding_function = load_embedding_model()
print("Models loaded successfully!")

# --- 3. Global State Management ---
# We need a place to store our RAG chain after it's been created.
# A global variable is a simple way to do this for a Gradio app.
rag_chain = None

# --- 4. Core Application Logic ---

def create_rag_chain_from_files(files):
    """
    This is the main function that processes the user's uploaded documents.
    It takes the files, splits them into chunks, embeds them, and creates the RAG chain.
    """
    global rag_chain
    if not files:
        return "Please upload at least one document to begin.", gr.update(visible=False)

    # Step 1: Load the documents from the uploaded files.
    print("Loading documents...")
    all_docs = []
    for file in files:
        file_path = file.name
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else: # Assuming .txt
            loader = TextLoader(file_path)
        all_docs.extend(loader.load())

    if not all_docs:
        return "Could not load any documents. Please check the file formats.", gr.update(visible=False)

    # Step 2: Split the documents into smaller, more manageable chunks.
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(all_docs)

    # Step 3: Create the vector store. This is where the magic of RAG happens!
    # Each chunk is converted to a numerical vector (embedding) and stored.
    print("Creating vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function, # We use our pre-loaded embedding model here.
    )

    # Step 4: Create the final RAG chain. This chain connects the document retriever
    # (our vector store) with the language model (our LLM).
    print("Creating RAG chain...")
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm, # Use our pre-loaded LLM.
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
    )

    # Let the user know that everything is ready!
    return "✅ Documents processed! You can now ask questions.", gr.update(visible=True)

# --- 5. Chat Interaction Logic ---
# These functions handle the back-and-forth of the chat interface.

def add_text(history, text):
    """
    Adds the user's message to the chat history. This creates a smooth,
    responsive experience where the user's message appears instantly.
    """
    if not text:
        return history, ""
    history = history + [(text, None)]
    return history, ""

def bot(history):
    """
    This is the "brain" of the chatbot. It takes the user's message,
    sends it to the RAG chain to get an answer, and streams the response back.
    """
    global rag_chain
    if rag_chain is None:
        history[-1][1] = "ERROR: Please upload and process documents first."
        return history

    # Get the last user message from the chat history
    user_message = history[-1][0]
    # Send it to the RAG chain to get a response
    response = rag_chain.invoke(user_message)
    # Update the chat history with the bot's answer
    history[-1][1] = response['result']
    return history

# --- 6. The Gradio Web Interface ---
# This section defines the layout and behavior of our web application.

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📄 Chat With Your Local Documents")
    gr.Markdown("Upload your PDFs or TXT files, and an AI will answer your questions based on their content.")

    # We'll have two main columns: one for uploading files, one for the chat.
    with gr.Row():
        # The left column for file uploads and processing.
        with gr.Column(scale=1):
            file_uploader = gr.File(
                label="Upload your documents (PDF, TXT)", file_count="multiple", file_types=[".pdf", ".txt"]
            )
            process_button = gr.Button("Process Documents", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False)

        # The right column for the chat interface.
        with gr.Column(scale=2):
            # The chat container is hidden at first and will only appear
            # after the user has successfully processed their documents.
            chat_container = gr.Column(visible=False)
            with chat_container:
                chatbot = gr.Chatbot(label="Chat", height=500)
                txt = gr.Textbox(label="Ask a question", placeholder="Type your question and press Enter...")
                clear_button = gr.ClearButton([txt, chatbot])

    # This defines what happens when the user clicks the "Process Documents" button.
    process_button.click(
        fn=create_rag_chain_from_files,
        inputs=file_uploader,
        outputs=[status_box, chat_container]
    )

    # This handles the chat submission. When the user presses Enter in the textbox...
    txt.submit(
        fn=add_text,               # ...first, their message is added to the chat history...
        inputs=[chatbot, txt],
        outputs=[chatbot, txt]
    ).then(
        fn=bot,                    # ...then, the bot function is called to generate a response.
        inputs=chatbot,
        outputs=chatbot
    )

# This is the standard Python way to launch the application.
if __name__ == "__main__":
    demo.launch(share=False)