"""Base entity for DeepSeek AI integration."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator, Callable
import json
import logging
import time
from typing import Any

import aiohttp
from voluptuous_openapi import convert

from homeassistant.components import conversation, media_source
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_entry_flow, device_registry as dr, llm
from homeassistant.helpers.entity import Entity
from homeassistant.util import ulid

from .const import (
    CONF_API_URL,
    CONF_CHAT_MODEL,
    CONF_LLM_HASS_API,
    CONF_MAX_HISTORY_MESSAGES,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_K,
    CONF_TOP_P,
    DOMAIN,
    ERROR_GETTING_RESPONSE,
    RECOMMENDED_MAX_HISTORY_MESSAGES,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_K,
    RECOMMENDED_TOP_P,
)

_LOGGER = logging.getLogger(__name__)


class DeepSeekBaseLLMEntity(Entity):
    """Base entity for DeepSeek AI LLM."""

    _attr_has_entity_name = False
    _attr_should_poll = False

    def __init__(
        self,
        entry: config_entry_flow.ConfigEntry,
        subentry: config_entry_flow.ConfigSubentry,
        default_model: str,
    ) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        self.default_model = default_model
        self._attr_unique_id = subentry.subentry_id
        self._attr_name = subentry.title

        # Get API key and API URL from runtime data
        self._api_key = entry.runtime_data
        self._api_url = entry.data.get(CONF_API_URL)

        # Device info
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="DeepSeek",
            model=subentry.data.get(CONF_CHAT_MODEL, default_model),
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    def _get_model_config(self) -> dict[str, Any]:
        """Get model configuration from options."""
        options = self.subentry.data
        configured_model = options.get(CONF_CHAT_MODEL, self.default_model)

        # Only use parameters that the DeepSeek API supports
        return {
            "model": configured_model,
            "temperature": options.get(CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE),
            "max_tokens": options.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS),
            "top_p": options.get(CONF_TOP_P, RECOMMENDED_TOP_P),
            "top_k": options.get(CONF_TOP_K, RECOMMENDED_TOP_K),
        }

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
    ) -> None:
        """Generate an answer for the chat log."""
        # Start timing the entire process
        start_time = time.time()
        _LOGGER.info("开始处理聊天日志，实体ID: %s", self.entity_id)
        
        model_config = self._get_model_config()

        # Build messages from chat log
        messages_start = time.time()
        messages = await self._async_convert_chat_log_to_messages(chat_log)
        messages_time = time.time() - messages_start
        _LOGGER.info("消息转换完成，耗时: %.3f秒，消息数量: %d", messages_time, len(messages))

        # Add tools if available
        tools = []
        if chat_log.llm_api:
            tools_start = time.time()
            tools.extend([
                self._format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ])
            tools_time = time.time() - tools_start
            _LOGGER.info("工具格式化完成，耗时: %.3f秒，工具数量: %d", tools_time, len(tools))

        # Build request parameters
        request_params = {
            "model": model_config.get("model"),
            "messages": messages,
            "stream": True,
            "temperature": model_config.get("temperature"),
            "max_tokens": model_config.get("max_tokens"),
            "top_p": model_config.get("top_p"),
            "top_k": model_config.get("top_k"),
        }

        if tools:
            request_params["tools"] = tools
        
        # Debug: Log the request parameters before sending
        _LOGGER.debug("请求参数（JSON序列化前）: %s", request_params)
        
        # Debug: Check tools structure
        if tools:
            _LOGGER.debug("工具数量: %d", len(tools))
            for i, tool in enumerate(tools):
                _LOGGER.debug("工具 %d: %s", i, tool)
                if 'function' in tool and 'parameters' in tool['function']:
                    params = tool['function']['parameters']
                    _LOGGER.debug("  参数类型: %s", type(params))
                    _LOGGER.debug("  参数: %s", params)

        try:
            # Call DeepSeek API with streaming via HTTP
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }

            # Use custom API URL if provided, otherwise use default
            api_url = self._api_url or "https://api.deepseek.com/chat/completions"
            
            _LOGGER.info("发送请求到: %s", api_url)
            _LOGGER.debug("请求头: %s", headers)

            # Start timing the API call
            api_call_start = time.time()
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    api_url,
                    json=request_params,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    api_call_time = time.time() - api_call_start
                    _LOGGER.info("API调用完成，耗时: %.3f秒，状态码: %d", api_call_time, response.status)
                    
                    if response.status != 200:
                        error_text = await response.text()
                        _LOGGER.error("API请求失败: %s", error_text)
                        raise HomeAssistantError(f"{ERROR_GETTING_RESPONSE}: {error_text}")

                    # Process streaming response with timing
                    stream_start = time.time()
                    token_count = 0
                    first_token_time = None
                    first_token_delay = 0
                    
                    async def timed_stream():
                        nonlocal token_count, first_token_time, first_token_delay
                        async for content in self._transform_stream(response):
                            # Count tokens in content
                            if "content" in content and content["content"]:
                                token_count += len(content["content"])
                                if first_token_time is None:
                                    first_token_time = time.time()
                                    first_token_delay = first_token_time - stream_start
                                    _LOGGER.info("收到第一个token，延迟: %.3f秒", first_token_delay)
                            yield content
                    
                    # Process streaming response
                    [
                        content
                        async for content in chat_log.async_add_delta_content_stream(
                            self.entity_id, timed_stream()
                        )
                    ]
                    
                    stream_time = time.time() - stream_start
                    total_time = time.time() - start_time
                    
                    # Calculate time breakdown
                    preprocessing_time = messages_time + tools_time
                    network_time = api_call_time + stream_time
                    other_time = total_time - preprocessing_time - network_time
                    
                    # Log detailed performance metrics
                    if token_count > 0:
                        tokens_per_second = token_count / stream_time if stream_time > 0 else 0
                        _LOGGER.info(
                            "DeepSeek处理完成 - 总耗时: %.3f秒\n"
                            "  预处理: %.3f秒 (消息转换: %.3f秒, 工具格式化: %.3f秒)\n"
                            "  网络请求: %.3f秒 (API调用: %.3f秒, 流式处理: %.3f秒)\n"
                            "  其他: %.3f秒\n"
                            "  Token统计: %d字符, 速度: %.1f字符/秒\n"
                            "  第一个token延迟: %.3f秒",
                            total_time,
                            preprocessing_time, messages_time, tools_time,
                            network_time, api_call_time, stream_time,
                            other_time,
                            token_count, tokens_per_second,
                            first_token_delay
                        )
                        
                        # Provide optimization suggestions
                        self._log_optimization_suggestions(
                            total_time, preprocessing_time, network_time,
                            first_token_delay,
                            tokens_per_second
                        )
                    else:
                        _LOGGER.info(
                            "DeepSeek处理完成 - 总耗时: %.3f秒 (无文本token)\n"
                            "  预处理: %.3f秒, 网络请求: %.3f秒, 其他: %.3f秒",
                            total_time, preprocessing_time, network_time, other_time
                        )

        except aiohttp.ClientError as err:
            _LOGGER.error("调用DeepSeek API时网络错误: %s", err)
            raise HomeAssistantError(f"{ERROR_GETTING_RESPONSE}: 网络错误") from err
        except Exception as err:
            _LOGGER.error("调用DeepSeek API时出错: %s", err, exc_info=True)
            raise HomeAssistantError(ERROR_GETTING_RESPONSE) from err

    async def _async_convert_chat_log_to_messages(
        self, chat_log: conversation.ChatLog
    ) -> list[dict[str, Any]]:
        """Convert chat log to DeepSeek message format."""
        _LOGGER.debug("开始转换聊天日志为消息格式")
        
        options = self.subentry.data
        max_history = options.get(CONF_MAX_HISTORY_MESSAGES, RECOMMENDED_MAX_HISTORY_MESSAGES)

        messages = []

        if not chat_log.content:
            _LOGGER.debug("聊天日志内容为空")
            return []

        # Add system messages
        system_count = 0
        for content in chat_log.content:
            if content.role == "system":
                messages.append({"role": "system", "content": content.content})
                system_count += 1
        _LOGGER.debug("添加了 %d 个系统消息", system_count)

        # Process history messages
        history_content = chat_log.content[1:-1] if len(chat_log.content) > 1 else []
        _LOGGER.debug("历史消息数量: %d", len(history_content))

        # Build history messages
        history_messages = []
        user_count = 0
        assistant_count = 0
        tool_result_count = 0
        
        for content in history_content:
            if content.role == "user":
                history_messages.append({"role": "user", "content": content.content})
                user_count += 1
            elif content.role == "assistant":
                # Check if assistant message has tool_calls
                if content.tool_calls:
                    # Convert tool_calls to DeepSeek format
                    tool_calls = [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.tool_name,
                                "arguments": json.dumps(tool_call.tool_args, ensure_ascii=False),
                            },
                        }
                        for tool_call in content.tool_calls
                    ]
                    history_messages.append({
                        "role": "assistant",
                        "content": content.content or "",
                        "tool_calls": tool_calls
                    })
                    _LOGGER.debug("助手消息包含 %d 个工具调用", len(tool_calls))
                else:
                    history_messages.append({"role": "assistant", "content": content.content})
                assistant_count += 1
            elif content.role == "tool_result":
                # Convert tool_result to JSON-serializable format
                tool_result = content.tool_result
                
                # Clean the tool_result to ensure it's JSON serializable
                tool_result = self._clean_for_json(tool_result)
                
                history_messages.append({
                    "role": "tool",
                    "tool_call_id": content.tool_call_id,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                })
                tool_result_count += 1
        
        _LOGGER.debug("历史消息统计 - 用户: %d, 助手: %d, 工具结果: %d", 
                     user_count, assistant_count, tool_result_count)

        # Limit history
        if max_history > 0:
            user_message_count = sum(1 for msg in history_messages if msg.get("role") == "user")
            if user_message_count > max_history:
                user_count = 0
                start_index = len(history_messages)
                for i in range(len(history_messages) - 1, -1, -1):
                    if history_messages[i].get("role") == "user":
                        user_count += 1
                        if user_count >= max_history:
                            start_index = i
                            break
                history_messages = history_messages[start_index:]
                _LOGGER.debug("历史消息限制生效，保留 %d 条消息", len(history_messages))

        # Add history to messages
        messages.extend(history_messages)

        # Add current user input
        last_content = chat_log.content[-1]
        if last_content.role == "user":
            messages.append({"role": "user", "content": last_content.content})
            _LOGGER.debug("添加当前用户输入，内容长度: %d", len(last_content.content))
        elif last_content.role == "assistant":
            # Check if assistant message has tool_calls
            if last_content.tool_calls:
                # Convert tool_calls to DeepSeek format
                tool_calls = [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.tool_name,
                            "arguments": json.dumps(tool_call.tool_args, ensure_ascii=False),
                        },
                    }
                    for tool_call in last_content.tool_calls
                ]
                messages.append({
                    "role": "assistant",
                    "content": last_content.content or "",
                    "tool_calls": tool_calls
                })
                _LOGGER.debug("添加当前助手消息，包含 %d 个工具调用", len(tool_calls))
            else:
                messages.append({"role": "assistant", "content": last_content.content})
                _LOGGER.debug("添加当前助手消息，内容长度: %d", len(last_content.content))
        elif last_content.role == "tool_result":
            # Convert tool_result to JSON-serializable format
            tool_result = last_content.tool_result
            
            # Clean the tool_result to ensure it's JSON serializable
            tool_result = self._clean_for_json(tool_result)
            
            messages.append({
                "role": "tool",
                "tool_call_id": last_content.tool_call_id,
                "content": json.dumps(tool_result, ensure_ascii=False),
            })
            _LOGGER.debug("添加当前工具结果消息")

        _LOGGER.debug("消息转换完成，总消息数量: %d", len(messages))
        return messages

    def _format_tool(
        self, tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
    ) -> dict[str, Any]:
        """Format tool for DeepSeek API."""
        # Like zhipuai, we use tool.parameters and convert it properly
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": self._convert_schema(tool.parameters, custom_serializer),
            },
        }

    def _convert_schema(
        self, schema: dict[str, Any], custom_serializer: Callable[[Any], Any] | None
    ) -> dict[str, Any]:
        """Convert schema to DeepSeek format."""
        # DeepSeek uses standard JSON Schema
        # Use voluptuous_openapi to convert the schema properly, exactly like zhipuai does
        _LOGGER.debug("Converting schema: %s", schema)
        try:
            converted = convert(
                schema,
                custom_serializer=custom_serializer if custom_serializer else llm.selector_serializer,
            )
            _LOGGER.debug("Conversion result type: %s, value: %s", type(converted), converted)
        except Exception as err:
            _LOGGER.warning("Failed to convert schema with custom_serializer: %s", err)
            # Fall back to basic conversion without custom_serializer
            try:
                converted = convert(schema, custom_serializer=llm.selector_serializer)
                _LOGGER.debug("Fallback conversion result type: %s, value: %s", type(converted), converted)
            except Exception as err2:
                _LOGGER.warning("Fallback conversion also failed: %s", err2)
                # If all else fails, return as-is
                _LOGGER.debug("Returning schema as-is: %s", schema)
                return schema
        
        # Ensure the result is a dict and clean any problematic fields
        result = self._ensure_dict_and_clean(converted)
        _LOGGER.debug("Final cleaned result: %s", result)
        return result
    
    def _ensure_dict_and_clean(self, obj: Any) -> dict[str, Any]:
        """Ensure the object is a dict and clean problematic fields."""
        _LOGGER.debug("Ensuring dict and cleaning: type=%s, value=%s", type(obj), obj)
        
        # If it's already a dict, clean it and return
        if isinstance(obj, dict):
            _LOGGER.debug("Object is already a dict, cleaning it")
            self._clean_dict(obj)
            return obj
        
        # If it has a __dict__ attribute, convert it to dict
        if hasattr(obj, '__dict__'):
            _LOGGER.debug("Object has __dict__, converting: %s", obj.__dict__)
            result = obj.__dict__.copy()
            self._clean_dict(result)
            return result
        
        # If it's a mapping-like object, try to convert it
        try:
            result = dict(obj)
            _LOGGER.debug("Converted mapping object to dict: %s", result)
            self._clean_dict(result)
            return result
        except (TypeError, ValueError) as err:
            # If we can't convert it, return an empty dict
            _LOGGER.warning("Could not convert schema object to dict: %s, error: %s", type(obj), err)
            return {}
    
    def _clean_dict(self, d: dict[str, Any]) -> None:
        """Clean problematic fields from a dict."""
        _LOGGER.debug("Cleaning dict: %s", d)
        if not isinstance(d, dict):
            _LOGGER.debug("Not a dict, skipping: %s", type(d))
            return
        
        # Remove external field if present
        if 'external' in d:
            _LOGGER.debug("Removing 'external' field from dict")
            del d['external']
        else:
            _LOGGER.debug("No 'external' field found in dict")
        
        # Recursively clean nested dicts and lists
        for key, value in list(d.items()):
            if isinstance(value, dict):
                self._clean_dict(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        self._clean_dict(item)
    
    def _clean_for_json(self, obj: Any) -> Any:
        """Clean object to ensure it's JSON serializable."""
        _LOGGER.debug("Cleaning for JSON: type=%s, value=%s", type(obj), obj)
        
        # Handle IntentResponse objects
        if hasattr(obj, '__class__') and obj.__class__.__name__ == 'IntentResponse':
            # Convert IntentResponse to a simple dict
            try:
                # Try to get the speech response
                if hasattr(obj, 'speech') and obj.speech:
                    return {"speech": obj.speech}
                elif hasattr(obj, 'response') and hasattr(obj.response, 'speech'):
                    return {"speech": obj.response.speech}
                else:
                    # Fallback to string representation
                    return {"result": str(obj)}
            except Exception:
                return {"result": "Intent executed"}
        
        # Handle objects with __dict__
        elif hasattr(obj, '__dict__'):
            # Convert to dict and clean recursively
            result = obj.__dict__.copy()
            return self._clean_dict_recursive(result)
        
        # Handle dicts
        elif isinstance(obj, dict):
            return self._clean_dict_recursive(obj)
        
        # Handle lists
        elif isinstance(obj, list):
            return [self._clean_for_json(item) for item in obj]
        
        # Handle basic JSON types
        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        
        # Handle other types - convert to string
        else:
            try:
                # Try to convert to dict first
                return dict(obj)
            except (TypeError, ValueError):
                # Fallback to string
                return str(obj)
    
    def _clean_dict_recursive(self, d: dict[str, Any]) -> dict[str, Any]:
        """Clean dict recursively to ensure JSON serializability."""
        if not isinstance(d, dict):
            return d
        
        result = {}
        for key, value in d.items():
            # Skip None values
            if value is None:
                continue
            
            # Clean the value
            result[key] = self._clean_for_json(value)
        
        return result
    
    def _log_optimization_suggestions(
        self,
        total_time: float,
        preprocessing_time: float,
        network_time: float,
        first_token_delay: float,
        tokens_per_second: float
    ) -> None:
        """Log optimization suggestions based on performance metrics."""
        suggestions = []
        
        # Analyze preprocessing time
        if preprocessing_time > 0.5:
            suggestions.append("预处理时间较长(>0.5秒)，建议：减少历史消息数量或简化工具定义")
        
        # Analyze network time
        if network_time > 3.0:
            suggestions.append("网络请求时间较长(>3秒)，建议：检查网络连接或使用更近的API端点")
        
        # Analyze first token delay (Time to First Token - TTFT)
        if first_token_delay > 2.0:
            suggestions.append("第一个token延迟较高(>2秒)，建议：减少max_tokens参数或使用更快的模型")
        elif first_token_delay > 1.0:
            suggestions.append("第一个token延迟适中(1-2秒)，对于复杂查询是正常的")
        
        # Analyze token generation speed
        if tokens_per_second < 10:
            suggestions.append("token生成速度较慢(<10字符/秒)，建议：检查网络质量或API负载")
        elif tokens_per_second < 20:
            suggestions.append("token生成速度正常(10-20字符/秒)")
        else:
            suggestions.append("token生成速度良好(>20字符/秒)")
        
        # Analyze total time
        if total_time > 5.0:
            suggestions.append("总处理时间较长(>5秒)，建议：综合优化上述各项")
        elif total_time > 3.0:
            suggestions.append("总处理时间适中(3-5秒)，对于复杂查询是正常的")
        else:
            suggestions.append("总处理时间良好(<3秒)")
        
        # Log suggestions
        if suggestions:
            _LOGGER.info("优化建议：")
            for i, suggestion in enumerate(suggestions, 1):
                _LOGGER.info("  %d. %s", i, suggestion)
        
        # Provide configuration tips
        config_tips = [
            "配置提示：",
            "1. 减少max_history_messages可以降低预处理时间",
            "2. 降低max_tokens可以加快第一个token响应",
            "3. 使用更简单的模型(如deepseek-chat)可以提高速度",
            "4. 确保网络连接稳定，API端点选择正确",
            "5. 对于简单查询，可以关闭工具调用功能"
        ]
        
        _LOGGER.debug("\n".join(config_tips))

    async def _transform_stream(
        self,
        response: aiohttp.ClientResponse,
    ) -> AsyncGenerator[
        conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict
    ]:
        """Transform DeepSeek SSE stream into HA format."""
        _LOGGER.debug("开始处理流式响应")
        
        buffer = ""
        has_started = False
        tool_call_buffer: dict[int, dict[str, Any]] = {}
        chunk_count = 0
        line_count = 0
        data_count = 0
        content_chunks = 0
        tool_call_chunks = 0
        total_content_length = 0
        stream_start = time.time()
        last_chunk_time = stream_start
        first_data_time = None
        last_data_time = stream_start
        chunk_delays = []

        async for chunk in response.content:
            if not chunk:
                continue

            chunk_count += 1
            current_time = time.time()
            chunk_delay = current_time - last_chunk_time
            last_chunk_time = current_time
            chunk_delays.append(chunk_delay)
            
            # 调整警告阈值：对于流式响应，1秒左右的间隔是正常的
            # 特别是当模型在"思考"或生成较长响应时
            if chunk_delay > 1.5:  # 将阈值从0.5秒提高到1.5秒
                _LOGGER.warning(
                    "流式响应chunk间隔较长: %.3f秒 (chunk %d)", 
                    chunk_delay, chunk_count
                )
            elif chunk_delay > 1.0:  # 1-1.5秒之间记录为调试信息
                _LOGGER.debug(
                    "流式响应chunk间隔: %.3f秒 (chunk %d)", 
                    chunk_delay, chunk_count
                )

            chunk_text = chunk.decode("utf-8", errors="ignore")
            buffer += chunk_text

            # Process complete lines
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                line_count += 1

                # Skip empty lines and end markers
                if not line or line == "data: [DONE]":
                    continue

                # Process SSE data lines
                if line.startswith("data: "):
                    data_str = line[6:]  # Remove "data: " prefix
                    if not data_str.strip():
                        continue

                    data_count += 1
                    current_data_time = time.time()
                    last_data_time = current_data_time
                    
                    if first_data_time is None:
                        first_data_time = current_data_time
                        first_data_delay = first_data_time - stream_start
                        _LOGGER.debug("收到第一个数据包，延迟: %.3f秒", first_data_delay)
                    
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        _LOGGER.debug("SSE数据解析失败: %s", data_str)
                        continue

                    if not data.get("choices"):
                        continue

                    delta = data["choices"][0].get("delta", {})

                    # Start assistant message if not started
                    if not has_started:
                        # For DeepSeek API, we need to start with an empty content
                        _LOGGER.debug("开始助手消息")
                        yield {"role": "assistant", "content": ""}
                        has_started = True

                    # Handle content delta
                    if "content" in delta and delta["content"]:
                        content_chunks += 1
                        content_length = len(delta["content"])
                        total_content_length += content_length
                        _LOGGER.debug("收到内容chunk %d: 长度=%d字符", content_chunks, content_length)
                        yield {"content": delta["content"]}

                    # Handle tool calls if present
                    if "tool_calls" in delta and delta["tool_calls"]:
                        tool_call_chunks += 1
                        _LOGGER.debug("收到工具调用chunk: %d个工具调用", len(delta["tool_calls"]))
                        for tc_delta in delta["tool_calls"]:
                            index = tc_delta.get("index", 0)

                            # Initialize tool call buffer if needed
                            if index not in tool_call_buffer:
                                tool_call_buffer[index] = {
                                    "id": tc_delta.get("id", ulid.ulid_now()),
                                    "type": "function",
                                    "function": {
                                        "name": "",
                                        "arguments": "",
                                    },
                                }

                            # Update tool call data
                            if "id" in tc_delta:
                                tool_call_buffer[index]["id"] = tc_delta["id"]
                            if "function" in tc_delta:
                                func = tc_delta["function"]
                                if "name" in func:
                                    tool_call_buffer[index]["function"]["name"] = func["name"]
                                    _LOGGER.debug("工具调用 %d 名称: %s", index, func["name"])
                                if "arguments" in func:
                                    tool_call_buffer[index]["function"]["arguments"] += func["arguments"]
                                    arg_len = len(func["arguments"])
                                    _LOGGER.debug("工具调用 %d 参数追加: %d字符", index, arg_len)

        stream_time = time.time() - stream_start
        
        # Calculate statistics
        avg_chunk_delay = sum(chunk_delays) / len(chunk_delays) if chunk_delays else 0
        max_chunk_delay = max(chunk_delays) if chunk_delays else 0
        
        # Log stream statistics with more details
        _LOGGER.info(
            "流式处理完成 - 总时间: %.3f秒, 数据包: %d, 内容chunk: %d (总长度: %d字符), "
            "工具调用chunk: %d, 平均chunk间隔: %.3f秒, 最大间隔: %.3f秒",
            stream_time, data_count, content_chunks, total_content_length,
            tool_call_chunks, avg_chunk_delay, max_chunk_delay
        )
        
        # Log timing breakdown
        if first_data_time is not None:
            time_to_first_data = first_data_time - stream_start
            active_stream_time = last_data_time - first_data_time if data_count > 1 else 0
            _LOGGER.debug(
                "时间分析 - 到第一个数据包: %.3f秒, 活跃流时间: %.3f秒, 空闲时间: %.3f秒",
                time_to_first_data, active_stream_time, stream_time - active_stream_time - time_to_first_data
            )

        # Yield final tool calls if any
        if tool_call_buffer:
            tool_calls = []
            for tc in tool_call_buffer.values():
                try:
                    args = json.loads(tc["function"]["arguments"]) if tc["function"]["arguments"] else {}
                    tool_calls.append(
                        llm.ToolInput(
                            id=tc["id"],
                            tool_name=tc["function"]["name"],
                            tool_args=args,
                        )
                    )
                    _LOGGER.debug("工具调用完成: %s, 参数长度: %d", 
                                 tc["function"]["name"], len(tc["function"]["arguments"]))
                except json.JSONDecodeError as err:
                    _LOGGER.warning("解析工具调用参数失败: %s", err)

            if tool_calls:
                _LOGGER.info("生成 %d 个工具调用", len(tool_calls))
                yield {"tool_calls": tool_calls}

        # End of stream
        _LOGGER.debug("流式响应结束")
        yield {"end": True}
