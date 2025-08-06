# =========== Copyright 2024 @ CAMEL-AI.org. All Rights Reserved. ===========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========== Copyright 2024 @ CAMEL-AI.org. All Rights Reserved. ===========
import json
from copy import deepcopy
from typing import Any

from tenacity import retry, stop_after_attempt, wait_fixed

from crab import Action, ActionOutput, BackendModel, BackendOutput, Message, MessageType
from crab.agents.utils import extract_text_and_code_prompts

try:
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    
    ibm_model_enable = True
except ImportError:
    ibm_model_enable = False


class IBMVisionModel(BackendModel):
    def __init__(
        self,
        model_id: str,
        project_id: str,
        api_key: str | None = None,
        url: str | None = None,
        history_messages_len: int = 0,
        tool_call_required: bool = False,
    ) -> None:
        if not ibm_model_enable:
            raise ImportError("Please install ibm_watsonx_ai to use IBMVisionModel")
        
        self.model = model_id
        self.parameters = {
            GenParams.MAX_NEW_TOKENS: 1024,
            GenParams.TEMPERATURE: 0.0,
            GenParams.TOP_P: 0.9
        }
        self.history_messages_len = history_messages_len

        assert self.history_messages_len >= 0

        # Initialize IBM Watson credentials and client
        credentials = Credentials(url=url, api_key=api_key)
        self.client = APIClient(credentials)
        self.client.set.default_project(project_id)
        
        self.model_inference = ModelInference(
            model_id=model_id,
            credentials={"url": url, "apikey": api_key},
            project_id=project_id,
            params=self.parameters,
        )

        self.tool_call_required: bool = tool_call_required
        self.system_message: str = "You are a helpful assistant."
        self.action_space: list[Action] | None = None
        self.action_schema: list[dict] | None = None
        self.token_usage: int = 0
        self.chat_history: list[list[dict]] = []
        self.support_tool_call = False

    def reset(self, system_message: str, action_space: list[Action] | None) -> None:
        self.system_message = system_message
        self.action_space = action_space
        self.action_schema = _convert_action_to_schema(self.action_space)
        self.token_usage = 0
        self.chat_history = []

    def chat(self, message: list[Message] | Message) -> BackendOutput:
        if isinstance(message, tuple):
            message = [message]
        request = self._fetch_from_memory()
        new_message = self._construct_new_message(message)
        request.append(new_message)
        response_message = self._call_api(request)
        self._record_message(new_message, response_message)
        return self._generate_backend_output(response_message)

    def _construct_new_message(self, message: list[Message]) -> dict[str, Any]:
        parts: list[dict] = []
        for content, msg_type in message:
            match msg_type:
                case MessageType.TEXT:
                    parts.append({
                        "type": "text",
                        "text": content,
                    })
                case MessageType.IMAGE_JPG_BASE64:
                    parts.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{content}"
                        }
                    })
        return {
            "role": "user",
            "content": parts,
        }

    def _fetch_from_memory(self) -> list[dict]:
        request: list[dict] = []
        
        request.append({
            "role": "system", 
            "content": [{"type": "text", "text": self.system_message}]
        })
        
        if self.history_messages_len > 0:
            fetch_history_len = min(self.history_messages_len, len(self.chat_history))
            for history_message in self.chat_history[-fetch_history_len:]:
                request = request + history_message
        return request

    def get_token_usage(self):
        return self.token_usage

    def _record_message(self, new_message: dict, response_message: Any) -> None:
        self.chat_history.append([new_message])
        
        assistant_content = self._extract_response_content(response_message)
        self.chat_history[-1].append({
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_content}]
        })

    @retry(
        wait=wait_fixed(10),
        stop=stop_after_attempt(7),
    )
    def _call_api(self, request_messages: list[dict]) -> Any:
        request_messages = _merge_request(request_messages)
        
        response = self.model_inference.chat(
            messages=request_messages,
            params=self.parameters
        )
        # Response
        print("=" * 50)
        print("IBM MODEL RESPONSE:")
        print(response)
        print("=" * 50)
        
        # Extract token usage
        if hasattr(response, 'usage'):
            usage = response.usage
            self.token_usage += getattr(usage, 'prompt_tokens', 0) + getattr(usage, 'completion_tokens', 0)
        elif isinstance(response, dict) and "usage" in response:
            usage = response["usage"]
            self.token_usage += usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        
        return response

    def _extract_response_content(self, response: Any) -> str:
        """Extract text content from IBM Watson response"""
        if hasattr(response, 'choices') and response.choices:
            return response.choices[0].message.content
        elif isinstance(response, dict):
            if "choices" in response and response["choices"]:
                return response["choices"][0]["message"].get("content", "")
            elif "generated_text" in response:
                return response["generated_text"]
            elif "results" in response and response["results"]:
                return response["results"][0].get("generated_text", "")
        elif hasattr(response, 'generated_text'):
            return response.generated_text
        elif isinstance(response, str):
            return response
        
        return str(response)

    def _generate_backend_output(self, response_message: Any) -> BackendOutput:
        content = self._extract_response_content(response_message)
        text_list, code_list = extract_text_and_code_prompts(content)
        
        action_list = []
        
        try:
            for code_block in code_list:
                action_object = json.loads(code_block)
                if "name" in action_object and "arguments" in action_object:
                    action_list.append(
                        ActionOutput(
                            name=action_object["name"], 
                            arguments=action_object["arguments"]
                        )
                    )
        except json.JSONDecodeError as e:
            print(f"[IBM MODEL ERROR] Failed to parse JSON from code block: {code_block}")
            print("[IBM MODEL ERROR] Model couldn't generate response in expected JSON format")
            return BackendOutput(
                message="Model couldn't generate response in expected JSON format",
                action_list=[], 
            )
        except KeyError as e:
            print(f"[IBM MODEL ERROR] Invalid action format in code block: {code_block}")
            print("[IBM MODEL ERROR] Model couldn't generate response in expected JSON format")
            return BackendOutput(
                message="Model couldn't generate response in expected JSON format",
                action_list=[],  
            )
        
        if not action_list:
            return BackendOutput(message=content, action_list=[])  
        else:
            return BackendOutput(
                message="".join(text_list),
                action_list=action_list,
            )


class IBMVisionModelJSON(IBMVisionModel):
    def __init__(
        self,
        model_id: str,
        project_id: str,
        api_key: str | None = None,
        url: str | None = None,
        parameters: dict[str, Any] | None = None,
        history_messages_len: int = 0,
    ) -> None:
        super().__init__(
            model_id,
            project_id,
            api_key,
            url,
            parameters,
            history_messages_len,
            False, 
        )
        self.support_tool_call = False

    def reset(self, system_message: str, action_space: list[Action] | None) -> None:
        super().reset(system_message, action_space)
        self.action_schema = None

    def _record_message(self, new_message: dict, response_message: Any) -> None:
        self.chat_history.append([new_message])
        
        assistant_content = self._extract_response_content(response_message)
        self.chat_history[-1].append({
            "role": "assistant", 
            "content": assistant_content
        })

    def _generate_backend_output(self, response_message: Any) -> BackendOutput:
        content = self._extract_response_content(response_message)
        text_list, code_list = extract_text_and_code_prompts(content)

        action_list = []
        
        # If no code blocks found, return message with empty action list
        if not code_list:
            print("[IBM MODEL WARNING] No code blocks found in response")
            return BackendOutput(
                message=content,
                action_list=[], 
            )
        
        try:
            for code_block in code_list:
                action_object = json.loads(code_block)
                if "name" in action_object and "arguments" in action_object:
                    action_list.append(
                        ActionOutput(
                            name=action_object["name"], 
                            arguments=action_object["arguments"]
                        )
                    )
                else:
                    print(f"[IBM MODEL ERROR] Missing 'name' or 'arguments' in action: {action_object}")
                    print("[IBM MODEL ERROR] Model couldn't generate response in expected JSON format")
                    return BackendOutput(
                        message="Model couldn't generate response in expected JSON format",
                        action_list=[],  
                    )
        except json.JSONDecodeError as e:
            print(f"[IBM MODEL Einstall ibm_watsonx_aiRROR] Failed to parse JSON from code block: {code_block}")
            print("[IBM MODEL ERROR] Model couldn't generate response in expected JSON format")
            return BackendOutput(
                message="Model couldn't generate response in expected JSON format",
                action_list=[],  
            )
        except KeyError as e:
            print(f"[IBM MODEL ERROR] Invalid action format in code block: {code_block}")
            print("[IBM MODEL ERROR] Model couldn't generate response in expected JSON format")
            return BackendOutput(
                message="Model couldn't generate response in expected JSON format",
                action_list=[], 
            )

        return BackendOutput(
            message="".join(text_list),
            action_list=action_list,
        )


def _merge_request(request: list[dict]) -> list[dict]:
    """Merge consecutive messages with same role - similar to Claude implementation"""
    if not request:
        return request
        
    merge_request = [deepcopy(request[0])]
    for idx in range(1, len(request)):
        if request[idx]["role"] == merge_request[-1]["role"]:
            # Merge content arrays
            if isinstance(merge_request[-1]["content"], list) and isinstance(request[idx]["content"], list):
                merge_request[-1]["content"].extend(request[idx]["content"])
            else:
                # Handle mixed content types
                merge_request[-1]["content"] = str(merge_request[-1]["content"]) + str(request[idx]["content"])
        else:
            merge_request.append(deepcopy(request[idx]))

    return merge_request


def _convert_action_to_schema(action_space: list[Action] | None) -> list[dict] | None:
    """Convert CRAB actions to schema format"""
    if action_space is None:
        return None
    
    actions = []
    for action in action_space:
        try:
            new_action = action.to_openai_json_schema()
            actions.append(new_action)
        except Exception:
            continue
    
    return actions