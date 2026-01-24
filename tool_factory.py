# tool_factory.py

import inspect
from docstring_parser import parse, DocstringReturns
from pydantic import create_model, Field, BaseModel
from typing import Callable, Any, Dict, Type, Optional, List, Union


class Tool:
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
    """
    一个工具工厂,用于从Python函数自动创建Tool对象
    """
    @staticmethod
    def _get_python_type_name(py_type: Any) -> str:
        """将Python类型对象转换为字符串表示,处理复杂类型。"""
        if hasattr(py_type, '__origin__'):  # 处理泛型,如 List[int], Optional[str]
            origin = py_type.__origin__
            args = py_type.__args__
            # 特殊处理 Optional[T],它等价于 Union[T, None]
            if origin is Union and len(args) == 2 and args[1] is type(None):
                return f"Optional[{ToolFactory._get_python_type_name(args[0])}]"
            
            arg_names = [ToolFactory._get_python_type_name(arg) for arg in args]
            return f"{origin.__name__}[{', '.join(arg_names)}]"
        elif hasattr(py_type, '__name__'): # 处理基本类型,如 int, str
            return py_type.__name__
        else: # 处理其他未知情况
            return "Any"

    @staticmethod
    def from_function(func: Callable[..., Any]) -> Tool:
        """
        将一个Python函数转换为一个Tool对象。
        """
        sig = inspect.signature(func)
        doc = parse(func.__doc__ or "")
        func_description = doc.short_description or func.__name__
        param_descriptions = {p.arg_name: p.description for p in doc.params}

        fields = {}
        for name, param in sig.parameters.items():
            if param.annotation is inspect.Parameter.empty:
                raise TypeError(
                    f"函数 '{func.__name__}' 的参数 '{name}' 缺少类型注解。"
                )
            
            field_args = {"description": param_descriptions.get(name, "")}
            # Pydantic v2 中,Optional[T] 的默认值自动为 None,无需特殊处理
            # 如果参数有默认值,则它本质上就是可选的
            if param.default is not inspect.Parameter.empty:
                field_args["default"] = param.default

            fields[name] = (param.annotation, Field(**field_args))
        
        input_schema_model = create_model(f"{func.__name__.capitalize()}Args", **fields)

        # --- 优化 output_schema 的生成逻辑 ---
        output_schema = {}
        return_type = sig.return_annotation
        
        # 尝试从文档字符串中解析返回描述
        if doc.returns:
            doc_returns: DocstringReturns = doc.returns
            output_schema["description"] = doc_returns.description
            # 如果文档字符串中指定了类型名,可以作为参考,但函数签名的类型注解更可靠
            output_schema["type"] = ToolFactory._get_python_type_name(return_type) if return_type is not inspect.Signature.empty else doc_returns.type_name or "Any"
        else:
            # 如果没有文档字符串,则退回到仅使用类型注解
            output_schema["description"] = "函数返回的结果。"
            output_schema["type"] = ToolFactory._get_python_type_name(return_type) if return_type is not inspect.Signature.empty else "Any"

        return Tool(
            name=func.__name__,
            description=func_description,
            input_schema=input_schema_model,
            # 将其包装在 "result" 键下,以保持与您原始结构的一致性
            output_schema={"result": output_schema},
            func=func,
        )
