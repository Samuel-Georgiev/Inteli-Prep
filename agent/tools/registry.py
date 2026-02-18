"""
Tool registration system for the interview agent.

Tools are plain Python functions registered with a name and description.
The registry handles execution and provides a schema for each tool.

Usage:
    registry = InterviewAgentTools()
    registry.register_tool("my_tool", my_function, "Does something useful")
    result = registry.execute_tool("my_tool", arg1="value1")
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict


class InterviewAgentTools:
    """Registry of callable tools available to the interview agent."""

    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, name: str, func: Callable, description: str) -> None:
        """
        Register a tool.

        Args:
            name:        Tool identifier used to call it.
            func:        Callable implementing the tool.
            description: Human-readable description of what the tool does.
        """
        sig = inspect.signature(func)
        params: Dict[str, str] = {}
        for param_name, param in sig.parameters.items():
            if param.annotation is inspect.Parameter.empty:
                params[param_name] = "any"
            else:
                ann = param.annotation
                params[param_name] = getattr(ann, "__name__", str(ann))

        self._tools[name] = {
            "function": func,
            "description": description,
            "parameters": params,
        }

    def execute_tool(self, name: str, **kwargs: Any) -> Any:
        """
        Execute a registered tool by name.

        Raises:
            ValueError: If the tool name is not registered.
        """
        if name not in self._tools:
            registered = list(self._tools.keys())
            raise ValueError(f"Tool '{name}' not found. Registered tools: {registered}")
        return self._tools[name]["function"](**kwargs)

    def list_tools(self) -> Dict[str, Dict[str, Any]]:
        """Return a summary of all registered tools (without the callable)."""
        return {
            name: {
                "description": info["description"],
                "parameters": info["parameters"],
            }
            for name, info in self._tools.items()
        }

    def __contains__(self, name: str) -> bool:
        return name in self._tools
