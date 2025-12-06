import requests
import json
import os


def test_qwen_vl_api(api_key):
    """
    测试Qwen-VL-Plus API key是否有效
    """
    # API端点 - 请根据实际API文档调整
    url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

    # 请求头
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # 简单的测试请求 - 纯文本消息
    payload = {
        "model": "qwen-vl-plus",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": "Hello, please respond with 'API test successful' if you can read this."
                }
            ]
        },
        "parameters": {
            "max_tokens": 50
        }
    }

    try:
        print("正在测试API key...")
        response = requests.post(url, headers=headers, json=payload, timeout=30)

        print(f"HTTP状态码: {response.status_code}")

        if response.status_code == 200:
            result = response.json()
            print("✅ API key有效！")
            print(f"响应内容: {result}")
            return True
        elif response.status_code == 401:
            print("❌ API key无效或已过期")
            return False
        elif response.status_code == 403:
            print("❌ 权限不足或API key没有访问权限")
            return False
        else:
            print(f"⚠️ 其他错误: {response.status_code}")
            print(f"错误信息: {response.text}")
            return False

    except requests.exceptions.Timeout:
        print("❌ 请求超时，请检查网络连接")
        return False
    except requests.exceptions.ConnectionError:
        print("❌ 网络连接错误")
        return False
    except requests.exceptions.RequestException as e:
        print(f"❌ 请求异常: {e}")
        return False
    except json.JSONDecodeError:
        print("❌ 响应格式错误")
        return False


def test_with_image(api_key):
    """
    可选：测试带图片的多模态功能
    """
    print("\n正在测试多模态功能...")

    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # 使用一个公开的图片URL进行测试
    payload = {
        "model": "qwen-vl-plus",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "image": "https://via.placeholder.com/300x200.png?text=Test+Image"
                        },
                        {
                            "text": "请描述这张图片"
                        }
                    ]
                }
            ]
        },
        "parameters": {
            "max_tokens": 100
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)

        if response.status_code == 200:
            print("✅ 多模态功能测试成功！")
            result = response.json()
            print(f"响应: {result}")
            return True
        else:
            print(f"多模态测试失败: {response.status_code}")
            return False

    except Exception as e:
        print(f"多模态测试异常: {e}")
        return False


def main():
    # 从环境变量获取API key，或者手动输入
    api_key = os.getenv('QWEN_API_KEY')

    if not api_key:
        print("请在环境变量中设置 QWEN_API_KEY，或在此输入您的API key:")
        api_key = input("API key: ").strip()

    if not api_key:
        print("❌ 未提供API key")
        return

    # 测试基本功能
    if test_qwen_vl_api(api_key):
        print("\n🎉 API key测试通过！")

        # 可选：测试多模态功能
        test_multimodal = input("\n是否测试多模态功能？(y/n): ").strip().lower()
        if test_multimodal == 'y':
            test_with_image(api_key)
    else:
        print("\n💡 可能的原因：")
        print("1. API key错误或已过期")
        print("2. 账户余额不足")
        print("3. 网络连接问题")
        print("4. API端点有变化")
        print("5. 模型名称不正确")


if __name__ == "__main__":
    main()