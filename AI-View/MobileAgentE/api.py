import base64
import requests
from time import sleep
import json

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def track_usage(res_json, api_key):
    """
    {'id': 'chatcmpl-AbJIS3o0HMEW9CWtRjU43bu2Ccrdu', 'object': 'chat.completion', 'created': 1733455676, 'model': 'gpt-4o-2024-11-20', 'choices': [...], 'usage': {'prompt_tokens': 2731, 'completion_tokens': 235, 'total_tokens': 2966, 'prompt_tokens_details': {'cached_tokens': 0, 'audio_tokens': 0}, 'completion_tokens_details': {'reasoning_tokens': 0, 'audio_tokens': 0, 'accepted_prediction_tokens': 0, 'rejected_prediction_tokens': 0}}, 'system_fingerprint': 'fp_28935134ad'}
    """
    model = res_json['model']
    usage = res_json['usage']
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        prompt_tokens, completion_tokens = usage['prompt_tokens'], usage['completion_tokens']
    elif "promptTokens" in usage and "completionTokens" in usage:
        prompt_tokens, completion_tokens = usage['promptTokens'], usage['completionTokens']
    elif "input_tokens" in usage and "output_tokens" in usage:
        prompt_tokens, completion_tokens = usage['input_tokens'], usage['output_tokens']
    else:
        prompt_tokens, completion_tokens = None, None
    
    prompt_token_price = None
    completion_token_price = None
    if prompt_tokens is not None and completion_tokens is not None:
        if "gpt-4o" in model:
            prompt_token_price = (2.5 / 1000000) * prompt_tokens
            completion_token_price = (10 / 1000000) * completion_tokens
        elif "gemini" in model:
            prompt_token_price = (1.25 / 1000000) * prompt_tokens
            completion_token_price = (5 / 1000000) * completion_tokens
        elif "claude" in model:
            prompt_token_price = (3 / 1000000) * prompt_tokens
            completion_token_price = (15 / 1000000) * completion_tokens
    return {
        # "api_key": api_key, # remove for better safety
        "id": res_json['id'] if "id" in res_json else None,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_token_price": prompt_token_price,
        "completion_token_price": completion_token_price
    }

def inference_chat(chat, model, api_url, token, usage_tracking_jsonl = None, max_tokens = 2048, temperature = 0.0):
    if token is None:
        raise ValueError("API key is required")
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }

    # 针对Qwen模型的特殊处理
    if "qwen" in model.lower():
        # 使用DashScope的API格式
        data = {
            "model": model,
            "input": {
                "messages": []
            },
            "parameters": {
                "max_tokens": max_tokens,
                "temperature": temperature
            }
        }

        # 转换消息格式
        for role, content in chat:
            # 处理多模态内容
            if isinstance(content, list):
                converted_content = []
                for item in content:
                    if isinstance(item, dict):
                        if item.get('type') == 'text':
                            converted_content.append({"text": item.get('text', '')})
                        elif item.get('type') == 'image_url':
                            # 处理图片URL
                            image_url = item['image_url']['url']
                            if image_url.startswith('data:image'):
                                # 提取base64数据
                                base64_data = image_url.split(',')[1]
                                converted_content.append({
                                    "image": base64_data
                                })
                            else:
                                converted_content.append({
                                    "image": image_url
                                })
                    else:
                        converted_content.append({"text": str(item)})
                data["input"]["messages"].append({
                    "role": role,
                    "content": converted_content
                })
            else:
                data["input"]["messages"].append({
                    "role": role,
                    "content": [{"text": content}]
                })
    else:
        data = {
            "model": model,
            "messages": [],
            "max_tokens": max_tokens,
            'temperature': temperature
        }

        if "claude" in model:
            if "47.88.8.18:8088" not in api_url:
                # using official api url
                headers = {
                    "x-api-key": token,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json"
                }
            for role, content in chat:
                if role == "system":
                    assert content[0]['type'] == "text" and len(content) == 1
                    data['system'] = content[0]['text']
                else:
                    converted_content = []
                    for item in content:
                        if item['type'] == "text":
                            converted_content.append({"type": "text", "text": item['text']})
                        elif item['type'] == "image_url":
                            converted_content.append({
                                "type": "image",
                                "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": item['image_url']['url'].replace("data:image/jpeg;base64,", "")
                                }
                            })
                        else:
                            raise ValueError(f"Invalid content type: {item['type']}")
                    data["messages"].append({"role": role, "content": converted_content})
        else:
            for role, content in chat:
                data["messages"].append({"role": role, "content": content})

    max_retry = 5
    sleep_sec = 20
    for attempt in range(max_retry):
        try:
            print(f"尝试第 {attempt + 1} 次请求...")

            # 增加超时设置
            timeout_config = (30, 60)  # (连接超时, 读取超时)

            if "qwen" in model.lower():
                # Qwen API调用
                response = requests.post(api_url, headers=headers, json=data, timeout=timeout_config)
                print(f"响应状态码: {response.status_code}")

                if response.status_code != 200:
                    print(f"API返回错误: {response.text}")
                    raise Exception(f"HTTP {response.status_code}: {response.text}")

                res_json = response.json()
                print(f"完整响应: {json.dumps(res_json, ensure_ascii=False, indent=2)}")

                # Qwen响应格式解析
                if 'output' in res_json and 'choices' in res_json['output']:
                    res_content = res_json['output']['choices'][0]['message']['content']
                elif 'output' in res_json and 'text' in res_json['output']:
                    res_content = res_json['output']['text']
                else:
                    # 尝试其他可能的响应格式
                    res_content = str(res_json)

            else:
                # 原有的其他模型处理
                response = requests.post(api_url, headers=headers, json=data, timeout=timeout_config)
                res_json = response.json()

                if "claude" in model:
                    res_content = res_json['content'][0]['text']
                else:
                    res_content = res_json['choices'][0]['message']['content']

            # 使用量跟踪
            if usage_tracking_jsonl:
                usage = track_usage(res_json, api_key=token)
                with open(usage_tracking_jsonl, "a") as f:
                    f.write(json.dumps(usage) + "\n")

            return res_content

        except requests.exceptions.Timeout:
            print(f"请求超时，{sleep_sec}秒后重试...")
        except requests.exceptions.ConnectionError:
            print(f"连接错误，{sleep_sec}秒后重试...")
        except requests.exceptions.RequestException as e:
            print(f"请求异常: {e}，{sleep_sec}秒后重试...")
        except KeyError as e:
            print(f"响应格式错误，缺少键: {e}")
            print(f"响应内容: {res_json}")
            # 不重试格式错误
            break
        except Exception as e:
            print(f"未知错误: {e}，{sleep_sec}秒后重试...")

        if attempt < max_retry - 1:  # 如果不是最后一次尝试
            print(f"等待 {sleep_sec} 秒后重试...")
            sleep(sleep_sec)
            sleep_sec *= 1.5  # 指数退避
        else:
            print(f"经过 {max_retry} 次重试后仍然失败")
            return None

    return None