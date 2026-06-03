import os
from langfuse.openai import OpenAI
from langfuse import observe, get_client
from dotenv import load_dotenv
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()


class HelloAgentsLLM:
    """
    为本书 "Hello Agents" 定制的 LLM 客户端。
    它用于调用任何兼容 OpenAI 接口的服务，并默认使用流式响应。
    """

    def __init__(
        self,
        model: str | None = None,
        apiKey: str | None = None,
        baseUrl: str | None = None,
        timeout: int | None = None,
    ) -> None:
        """
        初始化客户端。优先使用传入参数，如果未提供，则从环境变量加载。
        """
        model_id = model or os.getenv("LLM_MODEL_ID")
        api_key = apiKey or os.getenv("LLM_API_KEY")
        base_url = baseUrl or os.getenv("LLM_BASE_URL")

        if timeout is None:
            timeout = int(os.getenv("LLM_TIMEOUT", "60"))

        if not model_id:
            raise ValueError("模型 ID 必须被提供或在 .env 文件中定义。")

        if not api_key:
            raise ValueError("API 密钥必须被提供或在 .env 文件中定义。")

        if not base_url:
            raise ValueError("服务地址必须被提供或在 .env 文件中定义。")

        self.model: str = model_id
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    @observe()
    def think(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0,
    ) -> str | None:
        """
        调用大语言模型进行思考，并返回其响应。
        """
        print(f"🧠 正在调用 {self.model} 模型...")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
                stream_options={"include_usage": True},
            )

            print("✅ 大语言模型响应成功:")

            collected_content: list[str] = []

            for chunk in response:
                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush=True)
                collected_content.append(content)

            print()
            return "".join(collected_content)

        except Exception as e:
            print(f"❌ 调用 LLM API 时发生错误: {e}")
            return None


if __name__ == "__main__":
    try:
        llmClient = HelloAgentsLLM()

        exampleMessages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": "You are a helpful assistant that writes Python code.",
            },
            {
                "role": "user",
                "content": "写一个快速排序算法",
            },
        ]

        print("--- 调用 LLM ---")
        responseText = llmClient.think(exampleMessages)

        if responseText:
            print("\n\n--- 完整模型响应 ---")
            print(responseText)

    except ValueError as e:
        print(e)
    finally:
        get_client().flush()
