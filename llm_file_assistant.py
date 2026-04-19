import os
import json
import re
import urllib.request
import urllib.error
import openai
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from fs_tools import read_file, list_files, write_file, search_in_file

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
openai.api_key = OPENAI_API_KEY

HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
HUGGINGFACE_MODEL = os.getenv("HUGGINGFACE_MODEL", "google/flan-t5-small")
HUGGINGFACE_API_URL = f"https://api-inference.huggingface.co/models/{HUGGINGFACE_MODEL}"
HUGGINGFACE_LOCAL_PIPELINE = None

TOOL_INSTRUCTIONS = (
    "You are a file system assistant with access to these tools:\n"
    "1. read_file(filepath) - Read the content of a file (PDF, DOCX, or TXT) and extract text.\n"
    "2. list_files(directory, extension) - List files in a directory, optionally filtered by file extension.\n"
    "3. write_file(filepath, content) - Write content to a file, creating directories as needed.\n"
    "4. search_in_file(filepath, keyword) - Search for a keyword in a file and return matches with surrounding context.\n"
    "Rules:\n"
    "- If you need a tool, return ONLY a JSON object with keys 'tool' and 'arguments'.\n"
    "- Do not include any extra text when returning a tool call.\n"
    "- If you can answer directly, do not return JSON.\n"
    "- When a tool response is provided, use it to answer the user query directly and do not return JSON again.\n"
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
        prompt += "Use the tool response to answer the user query directly. Do not return JSON or repeat example output.\n"
    return prompt


def format_tool_result(function_name: str, tool_result: Any) -> str:
    if function_name == "list_files" and isinstance(tool_result, list):
        if not tool_result:
            return "No files found."
        lines = [f"- {item['name']}" for item in tool_result]
        return "Files in the directory:\n" + "\n".join(lines)

    if function_name == "read_file" and isinstance(tool_result, dict):
        if tool_result.get("success"):
            return tool_result.get("content", "") or "File is empty."
        return f"Failed to read file: {tool_result.get('error', 'Unknown error')}"

    if function_name == "write_file" and isinstance(tool_result, dict):
        if tool_result.get("success"):
            return "File written successfully."
        return f"Failed to write file: {tool_result.get('error', 'Unknown error')}"

    if function_name == "search_in_file" and isinstance(tool_result, dict):
        matches = tool_result.get("matches", [])
        if not matches:
            return "No matches found."
        formatted = []
        for index, match in enumerate(matches, start=1):
            formatted.append(f"Match {index}:\n{match.get('context', '').strip()}")
        return "\n\n".join(formatted)

    return json.dumps(tool_result, indent=2)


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


def parse_query_for_tool(query: str) -> Optional[Dict[str, Any]]:
    text = query.lower()
    if "list" in text and "file" in text:
        directory = "sample_resumes" if "sample_resumes" in text else "."
        return {"tool": "list_files", "arguments": {"directory": directory}}

    if "read" in text and "file" in text:
        words = query.split()
        for word in words:
            if any(ext in word for ext in [".txt", ".pdf", ".docx"]):
                return {"tool": "read_file", "arguments": {"filepath": word.strip('"\'')}}

    if "search" in text or "find" in text:
        keyword = None
        filepath = None
        words = query.split()
        if "in" in text:
            parts = query.split(" in ", 1)
            if len(parts) == 2:
                after_in = parts[1].strip().split()
                if after_in:
                    filepath = after_in[0].strip('"\'')
        if "for" in text:
            parts = query.split(" for ", 1)
            if len(parts) == 2:
                keyword = parts[1].strip('"\'')
        if filepath and keyword:
            return {"tool": "search_in_file", "arguments": {"filepath": filepath, "keyword": keyword}}

    return None


def get_huggingface_pipeline() -> Any:
    global HUGGINGFACE_LOCAL_PIPELINE
    if HUGGINGFACE_LOCAL_PIPELINE is not None:
        return HUGGINGFACE_LOCAL_PIPELINE

    if pipeline is None:
        raise RuntimeError(
            "The transformers library is not installed. Install it with 'pip install transformers torch' "
            "or set HUGGINGFACE_API_TOKEN to use the Hugging Face Inference API."
        )

    task = "text-generation"
    if any(keyword in HUGGINGFACE_MODEL.lower() for keyword in ["flan", "t5", "bloomz", "t0", "instruction"]):
        task = "text2text-generation"

    try:
        HUGGINGFACE_LOCAL_PIPELINE = pipeline(
            task,
            model=HUGGINGFACE_MODEL,
            device=-1,
        )
    except Exception as e:
        if HUGGINGFACE_MODEL != "gpt2":
            print(f"Warning: local model '{HUGGINGFACE_MODEL}' is not supported for {task}; falling back to gpt2 text-generation.")
            HUGGINGFACE_LOCAL_PIPELINE = pipeline(
                "text-generation",
                model="gpt2",
                device=-1,
            )
        else:
            raise RuntimeError(
                "Failed to create a local Hugging Face text-generation pipeline. "
                "Install a supported model or set HUGGINGFACE_API_TOKEN."
            ) from e

    return HUGGINGFACE_LOCAL_PIPELINE


def query_model_huggingface(prompt: str) -> str:
    if not HUGGINGFACE_API_TOKEN:
        raise RuntimeError("HUGGINGFACE_API_TOKEN is not set. Please set it in .env or your environment.")

    payload = json.dumps({
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 256,
            "temperature": 0.2,
        },
    }).encode("utf-8")

    request = urllib.request.Request(
        HUGGINGFACE_API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {HUGGINGFACE_API_TOKEN}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response_data = json.loads(response.read().decode("utf-8"))

        if isinstance(response_data, dict) and response_data.get("error"):
            raise RuntimeError(response_data["error"])

        if isinstance(response_data, list) and response_data:
            first_item = response_data[0]
            if isinstance(first_item, dict) and "generated_text" in first_item:
                return first_item["generated_text"].strip()

        if isinstance(response_data, dict) and "generated_text" in response_data:
            return response_data["generated_text"].strip()

        raise RuntimeError(f"Unexpected response from Hugging Face API: {response_data}")
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        raise RuntimeError(f"Hugging Face API request failed: {e.code} {e.reason}: {error_body}")
    except Exception as e:
        raise RuntimeError(f"Hugging Face API request failed: {e}")


def query_model_huggingface_local(prompt: str) -> str:
    pipe = get_huggingface_pipeline()
    result = pipe(
        prompt,
        max_new_tokens=256,
        temperature=0.2,
        return_full_text=False,
    )

    if isinstance(result, list) and result:
        first_item = result[0]
        if isinstance(first_item, dict) and "generated_text" in first_item:
            return first_item["generated_text"].strip()
        if isinstance(first_item, str):
            return first_item.strip()

    raise RuntimeError(f"Unexpected response from the local Hugging Face pipeline: {result}")


def query_model(prompt: str) -> str:
    if HUGGINGFACE_API_TOKEN:
        try:
            return query_model_huggingface(prompt)
        except RuntimeError as e:
            if pipeline is not None:
                print("Warning: Hugging Face Inference API failed, falling back to local transformers pipeline.")
                return query_model_huggingface_local(prompt)
            raise

    if pipeline is not None:
        return query_model_huggingface_local(prompt)

    # OpenAI implementation is preserved below as a commented reference.
    # if not OPENAI_API_KEY:
    #     raise RuntimeError("OPENAI_API_KEY is not set. Please set it in .env or your environment.")
    #
    # try:
    #     response = openai.ChatCompletion.create(
    #         model=OPENAI_MODEL,
    #         messages=[{"role": "user", "content": prompt}],
    #         temperature=0.2,
    #         max_tokens=256,
    #         n=1,
    #     )
    #     choices = response.get("choices", [])
    #     if not choices:
    #         raise RuntimeError("OpenAI API returned no choices.")
    #     return choices[0]["message"]["content"].strip()
    # except Exception as e:
    #     raise RuntimeError(f"OpenAI API request failed: {e}")

    raise RuntimeError(
        "HUGGINGFACE_API_TOKEN is not set and local transformers is not installed. "
        "Install transformers and torch or set HUGGINGFACE_API_TOKEN."
    )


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
            if not tool_call or not isinstance(tool_call, dict) or "tool" not in tool_call or "arguments" not in tool_call:
                tool_call = parse_query_for_tool(query)

            if tool_call and isinstance(tool_call, dict) and "tool" in tool_call and "arguments" in tool_call:
                function_name = tool_call["tool"]
                arguments = tool_call["arguments"]
                print(f"Executing tool: {function_name} with args: {arguments}")
                tool_result = call_tool(function_name, arguments)
                final_answer = format_tool_result(function_name, tool_result)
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
