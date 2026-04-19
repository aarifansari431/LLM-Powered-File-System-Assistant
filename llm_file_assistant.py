import os
import json
import re
import openai
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from fs_tools import read_file, list_files, write_file, search_in_file

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
openai.api_key = OPENAI_API_KEY

TOOL_INSTRUCTIONS = (
    "You are a file system assistant with access to these tools:\n"
    "1. read_file(filepath) - Read the content of a file (PDF, DOCX, or TXT) and extract text.\n"
    "2. list_files(directory, extension) - List files in a directory, optionally filtered by file extension.\n"
    "3. write_file(filepath, content) - Write content to a file, creating directories as needed.\n"
    "4. search_in_file(filepath, keyword) - Search for a keyword in a file and return matches with surrounding context.\n"
    "If you need a tool, return only a JSON object with keys 'tool' and 'arguments'.\n"
    "If you can answer directly, return the answer as plain text.\n"
    "Example JSON output: {\"tool\": \"list_files\", \"arguments\": {\"directory\": \"sample_resumes\"}}"
)


def build_prompt(query: str, tool_response: str = None) -> str:
    prompt = (
        TOOL_INSTRUCTIONS
        + "\n\n"
        + f"User query: {query}\n"
    )
    if tool_response is not None:
        prompt += f"Tool response: {tool_response}\n"
        prompt += "Based on the tool response above, answer the user query directly.\n"
    return prompt


def call_tool(function_name: str, arguments: Dict[str, Any]) -> Any:
    if function_name == "read_file":
        return read_file(arguments["filepath"])
    elif function_name == "list_files":
        extension = arguments.get("extension")
        return list_files(arguments["directory"], extension)
    elif function_name == "write_file":
        return write_file(arguments["filepath"], arguments["content"])
    elif function_name == "search_in_file":
        return search_in_file(arguments["filepath"], arguments["keyword"])
    else:
        return {"error": f"Unknown function: {function_name}"}


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"\{(?:[^{}]|\{[^{}]*\})*\}", text)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def query_model(prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set. Please set it in .env or your environment.")

    try:
        response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=256,
            n=1,
        )
        choices = response.get("choices", [])
        if not choices:
            raise RuntimeError("OpenAI API returned no choices.")
        return choices[0]["message"]["content"].strip()
    except Exception as e:
        raise RuntimeError(f"OpenAI API request failed: {e}")


def main():
    print("LLM-Powered File System Assistant")
    print("Enter natural language queries about resume files.")
    print("Type 'quit' to exit.\n")

    if not OPENAI_API_KEY:
        print("Warning: OPENAI_API_KEY is not set. The OpenAI API cannot be called without a valid key.")
        print("Create an OpenAI account and set OPENAI_API_KEY in .env for best results.\n")

    while True:
        try:
            query = input("Query: ").strip()
            if query.lower() == 'quit':
                break
            if not query:
                continue

            prompt = build_prompt(query)
            model_response = query_model(prompt)
            tool_call = extract_json_object(model_response)

            if tool_call and isinstance(tool_call, dict) and "tool" in tool_call and "arguments" in tool_call:
                function_name = tool_call["tool"]
                arguments = tool_call["arguments"]
                print(f"Executing tool: {function_name} with args: {arguments}")
                tool_result = call_tool(function_name, arguments)
                follow_up_prompt = build_prompt(query, tool_response=json.dumps(tool_result, indent=2))
                final_answer = query_model(follow_up_prompt)
                print("\nAssistant:", final_answer)
            else:
                print("\nAssistant:", model_response)

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            continue


if __name__ == "__main__":
    main()
