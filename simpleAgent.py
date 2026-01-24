import inspect
import json
from typing import Any, Callable, Dict, List, Literal, Optional, Type, Union

from docstring_parser import DocstringReturns, parse
from pydantic import BaseModel, Field, create_model, TypeAdapter
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv
from openai import OpenAI
from pprint import pprint

# ==============================================================================
# 1. 配置与客户端
# ==============================================================================

class LLMConfig(BaseSettings):
    """大模型配置类"""
    llm_url: str = Field(default="http://127.0.0.1:8000/v1", alias="LLM_BASE_URL" )
    llm_api_key: str = Field(default="your-api-key", alias="LLM_API_KEY")
    llm_model: str = Field(default="qwen", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_top_p: float = Field(default=1.0, alias="LLM_TOP_P")
    llm_max_tokens: int = Field(default=4096, alias="LLM_MAX_TOKENS")
    llm_timeout: float = Field(default=60.0, alias="LLM_TIMEOUT")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="ignore"
    )

class LLMClient:
    def __init__(self, config=None):
        if not config:
            load_dotenv()
            config = LLMConfig()
        self.base_url = config.llm_url
        self.api_key = config.llm_api_key
        self.model = config.llm_model
        self.temperature = config.llm_temperature
        self.top_p = config.llm_top_p
        self.max_tokens = config.llm_max_tokens
        self.timeout = config.llm_timeout

    def get_llm_client(self):
        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )

# ==============================================================================
# 2. 工具定义与工厂
# ==============================================================================

class Tool:
    """工具的基础表示类"""
    def __init__(
        self,
        name: str,
        description: str,
        input_schema: Type[BaseModel],
        output_schema: Dict[str, Any],
        func: Callable[..., Any],
    ):
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.func = func

    def __call__(self, **kwargs):
        return self.func(**kwargs)

class ToolFactory:
    """工具工厂, 用于从Python函数自动创建Tool对象"""
    @staticmethod
    def _get_python_type_name(py_type: Any) -> str:
        """将Python类型对象转换为字符串表示, 处理复杂类型, 递归解析"""
        if hasattr(py_type, '__origin__'):
            origin = py_type.__origin__
            args = py_type.__args__
            if origin is Union and len(args) == 2 and args[1] is type(None):
                return f"Optional[{ToolFactory._get_python_type_name(args[0])}]"
            arg_names = [ToolFactory._get_python_type_name(arg) for arg in args]
            return f"{origin.__name__}[{', '.join(arg_names)}]"
        elif hasattr(py_type, '__name__'):
            return py_type.__name__
        else:
            return "Any"

    @staticmethod
    def from_function(func: Callable[..., Any]) -> Tool:
        """将Python函数转换为Tool对象"""
        sig = inspect.signature(func)
        # docstring_parser库的parse函数可解析:
        # reStructuredText风格(使用:param)
        # Google风格(使用Args:)
        # Numpydoc风格
        doc = parse(func.__doc__ or "")
        # 第一行作为文档描述
        func_description = doc.short_description or func.__name__
        param_descriptions = {p.arg_name: p.description for p in doc.params}

        fields = {}
        for name, param in sig.parameters.items():
            if param.annotation is inspect.Parameter.empty:
                raise TypeError(f"函数 '{func.__name__}' 的参数 '{name}' 缺少类型注解")
            
            field_args = {"description": param_descriptions.get(name, "")}
            if param.default is not inspect.Parameter.empty:
                field_args["default"] = param.default

            fields[name] = (param.annotation, Field(**field_args))
        
        input_schema_model = create_model(f"{func.__name__.capitalize()}Args", **fields)
        
        output_schema = {}
        return_type = sig.return_annotation
        if doc.returns:
            doc_returns: DocstringReturns = doc.returns
            output_schema["description"] = doc_returns.description
            output_schema["type"] = ToolFactory._get_python_type_name(return_type) if return_type is not inspect.Signature.empty else doc_returns.type_name or "Any"
        else:
            output_schema["description"] = "函数返回的结果"
            output_schema["type"] = ToolFactory._get_python_type_name(return_type) if return_type is not inspect.Signature.empty else "Any"

        return Tool(
            name=func.__name__,
            description=func_description,
            input_schema=input_schema_model,
            output_schema={"result": output_schema},
            func=func,
        )

# ==============================================================================
# 3. 工具注册表
# ==============================================================================

class ToolRegistry:
    """管理和注册所有可用工具的注册表"""
    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        """手动注册 已经创建的Tool实例"""
        self.tools[tool.name] = tool

    def register_tool(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """装饰器 用于将一个函数自动转换为Tool并注册"""
        tool = ToolFactory.from_function(func)
        self.register(tool)
        return func

    def get(self, name: str) -> Tool:
        if name not in self.tools:
            raise ValueError(f"Tool '{name}' not found")
        return self.tools[name]

    def list_tools(self) -> List[Dict[str, Any]]:
        """为LLM生成工具的JSON Schema描述列表"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema.model_json_schema(),
                }
            }
            for tool in self.tools.values()
        ]

    def get_tool_call_args_type(self) -> Type[BaseModel]:
        """动态创建所有工具输入参数的Union类型"""
        input_args_models = [tool.input_schema for tool in self.tools.values()]
        if not input_args_models:
            return create_model("EmptyArgs")
        # 使用Union.__getitem__方法来正确创建Union类型
        return Union.__getitem__(tuple(input_args_models))

    def get_tool_names(self) -> Literal:
        """获取所有工具名称的Literal类型"""
        if not self.tools:
            return Literal[""]
        # 使用Literal.__getitem__方法来创建多值Literal
        tool_names = tuple(self.tools.keys())
        return Literal.__getitem__(tool_names)

# ==============================================================================
# 4. Agent
# ==============================================================================

class FinalAnswer(BaseModel):
    action: Literal["final"]
    answer: str

class LocalLLM:
    def __init__(self, llm_client, tool_registry):
        self.llm_client = llm_client
        self.client = llm_client.get_llm_client()
        self.model = llm_client.model
        self.tool_registry = tool_registry
        self.system_instruction = self._create_system_instruction()

    def _create_system_instruction(self) -> str:
        tools_description = json.dumps(
            self.tool_registry.list_tools(),
            indent=2,
            ensure_ascii=False
        )

        system_prompt = """
        你是一个可以与外部工具交互的对话式AI Agent.
        # 核心规则（必须遵守）:
        - 对于可由可用工具执行的操作, 禁止在系统内部执行.
        - 若存在能够完成任务某一部分的工具, 必须使用该工具.
        - 即使是简单或显而易见的步骤, 也不得跳过工具的使用.
        - 除非某一工具明确支持, 否则不得将多个操作合并为一个步骤.
        - 只有当没有可用工具能够进一步推进任务时, 你才能给出最终答案.

        # 工具使用规则:
        - 每次工具调用必须仅执行一项有意义的操作.
        - 若任务需要多项操作,必须按顺序调用工具.
        - 若存在多个适用工具,选择最具针对性的那一个.

        # 响应格式(严格遵守):
        - 回复必须只采用有效的JSON格式.
        - 切勿在 JSON 外部添加任何解释内容.
        - 每次回复必须仅选择一项操作.

        # Tool call format:
        {
        "action": "tool",
        "thought": "...",
        "tool_name": "...",
        "args": { ... }
        }

        # Final answer format:
        {
        "action": "final",
        "answer": "..."
        }""" + "\n\nAvailable tools with description:\n" + tools_description
        return system_prompt

    def _format_chat_history(self, history: list[dict]) -> list:
        # 此函数保持不变
        formatted_history = []
        for message in history:
            if message["role"] == "user":
                formatted_history.append({"role": "user", "content": message["content"]})
            elif message["role"] == "assistant":
                formatted_history.append({"role": "assistant", "content": message["content"]})
            elif message["role"] == "tool":
                # 简化工具返回信息的格式,使其更易于LLM理解
                formatted_history.append({"role": "tool", "content": json.dumps({"tool_name": message['tool_name'], "tool_response": message['tool_response']}, ensure_ascii=False)})
        return formatted_history

    def generate(self, history: list[dict]) -> str:
        formatted_history = self._format_chat_history(history)
        messages = [
            {"role": "system", "content": self.system_instruction}
        ] + formatted_history

        response = self.client.chat.completions.create(
            temperature=self.llm_client.temperature,
            top_p=self.llm_client.top_p,
            max_tokens=self.llm_client.max_tokens,
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content

class Agent:
    def __init__(self, llm, tool_registry, max_steps=5):
        self.llm = llm
        self.tool_registry = tool_registry
        self.history = []
        self.max_steps = max_steps
        self.ToolCall = self._create_tool_call_class()
        self.LLMResponse = Union[self.ToolCall, FinalAnswer]
        self.llm_response_adapter = TypeAdapter(self.LLMResponse)

    def _create_tool_call_class(self):
        """动态创建 ToolCall 类"""
        tool_name_literal = self.tool_registry.get_tool_names()
        tool_args_union = self.tool_registry.get_tool_call_args_type()

        class ToolCall(BaseModel):
            action: Literal["tool"]
            thought: str
            tool_name: tool_name_literal
            args: tool_args_union
        return ToolCall

    def run(self, user_input: str):
        self.history.append({"role": "user", "content": user_input})
        print(f"👤 User: {user_input}")

        for step in range(self.max_steps):
            print(f"\n--- Step {step + 1} ---")
            try:
                llm_output = self.llm.generate(self.history)
                print(f"🤖 LLM Raw Output:\n{llm_output}")
                action = self.llm_response_adapter.validate_json(llm_output)
            except Exception as e:
                error_msg = f"你的输出格式有误: {e}\n\n请严格按照指定的JSON格式之一输出。"
                print(f"⚠️ Agent: Validation Error: {e}")
                self.history.append({"role": "user", "content": error_msg})
                continue

            if action.action == "tool":
                print(f"🧠 Thought: {action.thought}")
                print(f"🛠️ Tool Call: {action.tool_name}({action.args.model_dump()})")
                self.history.append({"role": "assistant", "content": llm_output})
                
                tool = self.tool_registry.get(action.tool_name)
                result = tool(**action.args.model_dump())
                print(f"⚙️ Tool Result: {result}")

                self.history.append({"role": "tool", "tool_name": tool.name, "tool_response": result})
                continue

            if action.action == "final":
                print(f"✅ Final Answer: {action.answer}")
                self.history.append({"role": "assistant", "content": llm_output})
                return action.answer
        
        raise RuntimeError("Agent did not terminate within max_steps")

# ==============================================================================
# 5. 主程序入口
# ==============================================================================

if __name__ == "__main__":
    # 初始化工具注册表
    registry = ToolRegistry()

    # --- 使用 @registry.register_tool 装饰器定义和注册工具 ---
    @registry.register_tool
    def add(a: int, b: int = 10) -> int:
        """
        计算两个整数的和。

        :param a: 第一个整数。
        :param b: 第二个整数,默认为10。
        :return: 两个整数相加的结果。
        """
        return a + b

    @registry.register_tool
    def get_weather(city: str, days: Optional[List[str]] = None) -> Dict[str, str]:
        """
        查询一个城市的天气信息。

        :param city: 需要查询天气的城市名称,例如 '北京'。
        :param days: 一个可选的日期字符串列表,例如 ['今天', '明天']。
        :return: 一个包含天气信息的字典。
        """
        if days:
            return {"status": f"正在查询 {city} 在 {', '.join(days)} 的天气..."}
        return {"status": f"正在查询 {city} 的实时天气..."}
    
    
    # --- 使用 registry.register 手动定义和注册工具 ---
    def multiply(a: int, b: int) -> int:
        return a * b


    class ToolMultiplyArgs(BaseModel):
        a: int
        b: int    

    registry.register(
        Tool(
            name="multiply",
            description="Multiply two numbers",
            input_schema=ToolMultiplyArgs,
            output_schema={"result": "int"},
            func=multiply,
        )
    )


    # --- 初始化并运行 Agent ---
    
    # 初始化本地模型客户端
    llm_config = LLMConfig()
    llm_client = LLMClient(llm_config)
    
    llm = LocalLLM(llm_client, registry)
    agent = Agent(llm, registry)
    

    # (可选) 打印生成的系统提示,以验证工具Schema是否正确
    # print("--- Generated System Instruction ---")
    print(llm.system_instruction)
    # print("=" * 40)

    # --- 运行 Agent 示例 ---
    try:
        # 示例1: 简单计算
        final_answer_1 = agent.run("你好！帮我计算 5 和 25 的和。")
        print(f"\n 最终答复: {final_answer_1}\n" + "=" * 40)

        # 示例2: 测试默认参数
        # 注意：Agent的状态（history）是连续的,所以它会基于上文进行回答
        # 如果想进行独立的对话,需要重新创建Agent实例
        agent_2 = Agent(llm, registry)
        final_answer_2 = agent_2.run("帮我执行 add 函数,参数 a 是 50。")
        print(f"\n 最终答复: {final_answer_2}\n" + "=" * 40)

        # 示例3: 测试复杂类型
        agent_3 = Agent(llm, registry)
        final_answer_3 = agent_3.run("上海明天和后天的天气怎么样？")
        print(f"\n 最终答复: {final_answer_3}\n" + "=" * 40)

    except Exception as e:
        print(f"\n\nAn error occurred during agent execution: {e}")

