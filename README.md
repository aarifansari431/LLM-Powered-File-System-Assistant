# LLM-Powered File System Assistant

A production-grade Python application demonstrating LLM function calling (tool use) with file system tools for parsing resume files.

## 🎯 Project Goal

This project showcases how Large Language Models (LLMs) can autonomously call file system tools to read, search, list, and write resume files based on natural language user queries. It demonstrates structured tool interfaces, file I/O handling, and contextual search capabilities.

## 🏗️ Architecture

The application consists of two main modules:

### `fs_tools.py`
Core file system utilities providing:
- `read_file()`: Reads PDF, DOCX, and TXT files
- `list_files()`: Lists files in directories with optional extension filtering
- `write_file()`: Writes content to files, creating directories as needed
- `search_in_file()`: Performs case-insensitive keyword searches with context

### `llm_file_assistant.py`
LLM integration layer that:
- Defines tool usage instructions and manages model interaction
- Manages conversation flow with tool execution
- Provides an interactive command-line interface

## 📋 Requirements

- Python 3.8+
- OpenAI API key

## 🚀 Setup Instructions

1. **Clone or download the project**
   ```bash
   cd /path/to/project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```
   
   Get your key from [OpenAI account settings](https://platform.openai.com/account/api-keys). A free account is sufficient for most uses.

4. **Note on API Access**

   This project now uses the OpenAI Chat Completion API. You can optionally set `OPENAI_MODEL` in `.env` if you want to use a different supported model.

5. **Prepare sample data**
   
   The `sample_resumes/` directory contains sample resume files in TXT format. You can add your own PDF/DOCX files here.

## 🏃‍♂️ How to Run

Run the interactive assistant:

```bash
python llm_file_assistant.py
```

You'll see a prompt where you can enter natural language queries about the resume files.

## 💬 Example Queries

Try these sample queries:

- "List all resume files in the sample_resumes folder"
- "Read the resume for John Doe"
- "Find resumes mentioning Python experience"
- "Search for Angular skills in all resumes"
- "Create a summary file for Jane Smith's resume"

## 🔧 Supported File Types

- **TXT**: Plain text files
- **PDF**: Portable Document Format (using pdfplumber)
- **DOCX**: Microsoft Word documents (using python-docx)

## 🛠️ Tool Functions

The LLM can call these tools automatically:

1. **read_file**: Extract text content from files
2. **list_files**: Browse directory contents
3. **write_file**: Create or update files
4. **search_in_file**: Find keywords with context

## 📊 Data Flow

1. User enters a natural language query
2. Query is sent to the OpenAI Chat Completion API with tool usage instructions
3. If the model decides to use a tool, it returns a JSON tool call
4. The assistant executes the tool call and feeds the result back to the model
5. The model generates a final natural language response

## 🧪 Testing

The application includes comprehensive error handling and logging. Check the console output for debugging information.

## 🔒 Security Notes

- API keys are loaded from environment variables
- File operations are sandboxed to the specified directories
- No network calls except to the OpenAI API unless you change the implementation

## 📈 Production Considerations

- Add rate limiting for API calls
- Implement caching for frequently accessed files
- Add authentication and authorization
- Use async processing for large file operations
- Add comprehensive input validation

## 🤝 Contributing

This is an educational project demonstrating LLM tool calling patterns. Feel free to extend it with additional tools or file types.
