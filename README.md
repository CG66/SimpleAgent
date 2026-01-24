# Simple Agent with Local LLM

一个简单的 AI Agent 框架，支持本地大模型和工具调用。基于 Pydantic 实现结构化响应

## ✨ 功能特性

- 🛠️ **工具注册机制** - 装饰器自动从函数生成 Schema
- 📐 **结构化响应** - 使用 Pydantic 确保输出格式严格验证
- 🏠 **本地模型** - 提供LLM API
- 🎯 **ReAct策略** - Agent 自动决定何时使用工具或给出最终答案

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install openai pydantic pydantic-settings python-dotenv docstring-parser
```

或创建 `requirements.txt`:

```
openai>=1.0.0
pydantic>=2.0.0
pydantic-settings>=2.0.0
python-dotenv>=1.0.0
docstring-parser>=0.15
```

### 2. 配置环境变量

创建 `.env` 文件（可选）：

```env
# 本地模型 API 地址
LLM_BASE_URL=http://127.0.0.1:8000/v1

# API 密钥（本地模型通常不需要）
LLM_API_KEY=your-api-key

# 模型名称
LLM_MODEL=qwen

# 温度参数（推荐 0.0 以获得稳定的工具调用）
LLM_TEMPERATURE=0.0

# Top-p 采样
LLM_TOP_P=1.0

# 最大输出 token 数
LLM_MAX_TOKENS=4096

# 请求超时时间（秒）
LLM_TIMEOUT=60.0
```

### 3. 运行程序

```bash
python simpleAgent.py
```

程序会自动执行三个示例任务，展示 Agent 的功能。

## 🏗️ 架构说明

### 核心组件

| 组件 | 说明 |
|------|------|
| `LLMConfig` | 基于 Pydantic Settings 的配置类，从环境变量读取配置 |
| `LLMClient` | OpenAI 客户端封装，管理 API 连接 |
| `LocalLLM` | 本地模型接口，处理与 LLM 的交互和格式化 |
| `Tool` | 工具抽象类，定义工具的基本结构 |
| `ToolFactory` | 工厂类，自动从 Python 函数创建 Tool 对象 |
| `ToolRegistry` | 工具注册中心，管理所有可用工具 |
| `Agent` | 主执行引擎，协调 LLM 和工具调用 |

### 工作流程

```
用户输入
    ↓
Agent.run() → 添加到对话历史
    ↓
LocalLLM.generate() → 生成 JSON 响应
    ↓
    ├─ action = "tool" → 执行工具 → 记录结果 → 循环
    │
    └─ action = "final" → 返回最终答案
```

### 数据流向

```python
# 1. 定义工具（带类型注解和文档）
@registry.register_tool
def my_tool(x: int, y: str = "default") -> str:
    """工具描述"""
    return f"Result: {x} {y}"

# 2. ToolFactory 自动生成 Schema
# {
#   "type": "function",
#   "function": {
#     "name": "my_tool",
#     "description": "工具描述",
#     "parameters": {
#       "type": "object",
#       "properties": {
#         "x": {"type": "integer", "description": ""},
#         "y": {"type": "string", "default": "default", "description": ""}
#       },
#       "required": ["x"]
#     }
#   }
# }

# 3. Agent 动态创建验证模型
ToolCall = BaseModel {
    action: Literal["tool"]
    thought: str
    tool_name: Literal["my_tool", ...]
    args: Union[MyToolArgs, OtherToolArgs, ...]
}

# 4. LLM 输出 → 自动验证 → 执行
```

## 🔧 自定义工具

### 方式一：使用装饰器（推荐）

```python
from typing import Optional, List
from simpleAgent import ToolRegistry

registry = ToolRegistry()

@registry.register_tool
def search_weather(city: str, days: Optional[List[str]] = None) -> Dict[str, str]:
    """
    查询城市天气信息。

    :param city: 需要查询的城市名称
    :param days: 可选的日期列表，如 ['今天', '明天']
    :return: 包含天气信息的字典
    """
    if days:
        return {"status": f"查询 {city} 在 {', '.join(days)} 的天气..."}
    return {"status": f"查询 {city} 的实时天气..."}
```

### 方式二：手动注册

```python
from pydantic import BaseModel, Field
from simpleAgent import Tool, ToolRegistry

class CalculatorArgs(BaseModel):
    """计算器输入参数"""
    a: float = Field(description="第一个数字")
    b: float = Field(description="第二个数字")
    operation: str = Field(description="运算操作: add, sub, mul, div")

def calculator(a: float, b: float, operation: str) -> float:
    """执行基本运算"""
    ops = {
        "add": a + b,
        "sub": a - b,
        "mul": a * b,
        "div": a / b if b != 0 else 0
    }
    return ops.get(operation, 0)

registry = ToolRegistry()
registry.register(Tool(
    name="calculator",
    description="执行基本数学运算",
    input_schema=CalculatorArgs,
    output_schema={"result": {"type": "float", "description": "计算结果"}},
    func=calculator
))
```

### 工具编写规范

1. **必须添加类型注解** - 所有参数和返回值都需要类型标注
2. **编写清晰的文档字符串** - 支持多种风格的 docstring
3. **合理设置默认值** - 有默认值的参数会被视为可选
4. **避免复杂的嵌套类型** - 保持参数结构简单清晰

## 📝 使用示例

### 基础用法

```python
from simpleAgent import LLMConfig, LLMClient, LocalLLM, Agent, ToolRegistry

# 1. 初始化配置和客户端
config = LLMConfig()
llm_client = LLMClient(config)

# 2. 创建工具注册表并注册工具
registry = ToolRegistry()

@registry.register_tool
def add(a: int, b: int = 10) -> int:
    """计算两个整数的和"""
    return a + b

# 3. 初始化 LLM 和 Agent
llm = LocalLLM(llm_client, registry)
agent = Agent(llm, registry)

# 4. 运行 Agent
answer = agent.run("请计算 5 和 25 的和")
print(answer)  # 30
```

### 多工具场景

```python
@registry.register_tool
def get_current_time(timezone: str = "UTC") -> str:
    """获取指定时区的当前时间"""
    return f"2024-01-15 12:00:00 ({timezone})"

@registry.register_tool  
def send_message(to: str, content: str) -> bool:
    """发送消息给指定用户"""
    return True

agent = Agent(llm, registry)
answer = agent.run("获取北京时间然后发给 Alice")
```

### 独立对话

```python
# 每次创建新的 Agent 实例以保持对话独立
agent1 = Agent(llm, registry)
result1 = agent1.run("计算 3+5")

agent2 = Agent(llm, registry)  
result2 = agent2.run("计算 10+20")
```

## 📊 输出格式

### Tool Call 格式

```json
{
  "action": "tool",
  "thought": "用户需要计算两个数的和，应该使用 add 工具",
  "tool_name": "add",
  "args": {
    "a": 5,
    "b": 25
  }
}
```

### Final Answer 格式

```json
{
  "action": "final",
  "answer": "5 和 25 的和是 30"
}
```

## 🔑 技术栈

- **Python 3.8+** - 编程语言
- **OpenAI API** - LLM 交互接口（兼容本地模型）
- **Pydantic v2** - 数据验证和模型定义
- **Pydantic Settings** - 配置管理
- **python-dotenv** - 环境变量加载
- **docstring-parser** - 文档字符串解析

## ⚙️ 配置说明

### LLMConfig 参数

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| `llm_url` | `LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | 本地模型 API 地址 |
| `llm_api_key` | `LLM_API_KEY` | `your-api-key` | API 密钥 |
| `llm_model` | `LLM_MODEL` | `qwen` | 模型名称 |
| `llm_temperature` | `LLM_TEMPERATURE` | `0.0` | 温度参数（0-1） |
| `llm_top_p` | `LLM_TOP_P` | `1.0` | Top-p 采样 |
| `llm_max_tokens` | `LLM_MAX_TOKENS` | `4096` | 最大输出 tokens |
| `llm_timeout` | `LLM_TIMEOUT` | `60.0` | 请求超时（秒） |

### Agent 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_steps` | `5` | 最大执行步数（防止无限循环） |

## 📌 注意事项

1. **模型要求**
   - 推荐使用 `temperature=0.0` 以获得稳定的工具调用
   - 模型需要具备足够的指令遵循能力

2. **工具规范**
   - 所有函数参数必须有类型注解
   - 工具名称建议使用动词或动宾结构
   - 避免在工具中执行长时间阻塞操作

3. **性能优化**
   - 可以调整 `max_tokens` 以控制输出长度
   - 对于复杂任务，可以适当增加 `max_steps`
   - 使用本地模型时注意并发请求限制

## 🧪 兼容的本地模型

本框架兼容任何 OpenAI API 格式的本地 LLM，包括但不限于：

- vLLM
- Ollama
- LocalAI
- text-generation-webui
- Xinference
- TensorRT-LLM

只要提供兼容的 `/v1/chat/completions` 接口即可使用。

## 📄 许可证

本项目代码开源，可自由使用和修改。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

