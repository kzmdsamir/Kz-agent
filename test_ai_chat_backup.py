import requests
import json
from colorama import init, Fore, Style

init()

# ----------------------------
# CONFIGURATION
# ----------------------------
API_URL = "http://127.0.0.1:8888/v1/chat/completions"
API_KEY = "sk-unsloth-728a32ec9a7945fbbd11f79402b62f14"  
MODEL_NAME = "lmstudio-community/Qwen3.8-27B-GGUF:Q4_K_M"

# ----------------------------
# HELPERS
# ----------------------------
def print_header():
    print(Fore.CYAN + Style.BRIGHT + "=" * 50)
    print("🤖 Custom Local Model Chat Interface")
    print(f"Model: {MODEL_NAME}")
    print(f"API:   {API_URL}")
    print("=" * 50 + Style.RESET_ALL)

def print_error(message):
    print(Fore.RED + Style.BRIGHT + f"❌ Error: {message}" + Style.RESET_ALL)

def stream_response_and_collect(response):
    """
    Parse streaming SSE response, print tokens, and return full text.
    """
    full_text = ""
    for line in response.iter_lines():
        if not line:
            continue
        line = line.decode('utf-8')
        if line.startswith("data: "):
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                data = json.loads(data_str)
                if "choices" in data and len(data["choices"]) > 0:
                    delta = data["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        full_text += content
                        print(content, end="", flush=True)
            except json.JSONDecodeError:
                pass
    print()  # Newline after response
    return full_text

def send_chat(messages):
    """
    Send a chat request and return the assistant's full response.
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": True
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload, stream=True)
        response.raise_for_status()
        full_text = stream_response_and_collect(response)
        return full_text
    except requests.exceptions.ConnectionError:
        print_error("Could not connect to the API. Is LM Studio running?")
        return ""
    except requests.exceptions.HTTPError as e:
        print_error(f"HTTP Error: {e}")
        try:
            print(response.text)
        except:
            pass
        return ""
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        return ""

# ----------------------------
# MAIN CHAT LOOP
# ----------------------------
def main():
    print_header()
    messages = []

    print(Fore.GREEN + "💬 Type your message. Type 'exit' to quit.\n" + Style.RESET_ALL)

    while True:
        try:
            user_input = input(Fore.BLUE + Style.BRIGHT + "You: " + Style.RESET_ALL)
        except (EOFError, KeyboardInterrupt):
            print("\n" + Fore.GREEN + "👋 Goodbye!" + Style.RESET_ALL)
            break

        if user_input.strip().lower() in ['exit', 'quit', 'q']:
            print(Fore.GREEN + "👋 Goodbye!" + Style.RESET_ALL)
            break

        if not user_input.strip():
            continue

        # Append user message
        messages.append({"role": "user", "content": user_input})

        # Get and display response
        print(Fore.YELLOW + Style.BRIGHT + "Assistant: " + Style.RESET_ALL, end="")
        assistant_response = send_chat(messages)

        # Append assistant response to history
        if assistant_response:
            messages.append({"role": "assistant", "content": assistant_response})

if __name__ == "__main__":
    main()