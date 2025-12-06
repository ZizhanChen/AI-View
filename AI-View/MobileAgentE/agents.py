from dataclasses import dataclass, field
from abc import ABC, abstractmethod

from dataclasses import dataclass, field
from MobileAgentE.api import encode_image
from MobileAgentE.controller import tap, swipe, type, back, home, switch_app, enter, save_screenshot_to_file
from MobileAgentE.text_localization import ocr
import copy
import re
import json
import time
import os

from MobileAgentE.DFC_module import MultiAppIntentManager
from MobileAgentE.DFC_module import ADBIntentExecutor

import builtins

# 首先，确保 type 函数是Python内置的
def ensure_builtin_type():
    """确保 type 函数是Python内置版本"""
    if not hasattr(builtins, 'type'):
        raise RuntimeError("Python builtin 'type' function is missing!")

    # 检查当前作用域中的 type 是否被覆盖
    global type
    if type.__name__ != 'type' or not callable(type):
        print("WARNING: 'type' function has been overridden! Restoring builtin...")
        type = builtins.type

    return builtins.type

# 在文件开头调用这个函数
type = ensure_builtin_type()

### Helper Functions ###

def add_response(role, prompt, chat_history, image=None):
    new_chat_history = copy.deepcopy(chat_history)
    if image:
        base64_image = encode_image(image)
        content = [
            {
                "type": "text", 
                "text": prompt
            },
            {
                "type": "image_url", 
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            },
        ]
    else:
        content = [
            {
            "type": "text", 
            "text": prompt
            },
        ]
    new_chat_history.append([role, content])
    return new_chat_history


def add_response_two_image(role, prompt, chat_history, image):
    new_chat_history = copy.deepcopy(chat_history)

    base64_image1 = encode_image(image[0])
    base64_image2 = encode_image(image[1])
    content = [
        {
            "type": "text", 
            "text": prompt
        },
        {
            "type": "image_url", 
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image1}"
            }
        },
        {
            "type": "image_url", 
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image2}"
            }
        },
    ]

    new_chat_history.append([role, content])
    return new_chat_history


def print_status(chat_history):
    print("*"*100)
    for chat in chat_history:
        print("role:", chat[0])
        print(chat[1][0]["text"] + "<image>"*(len(chat[1])-1) + "\n")
    print("*"*100)


def extract_json_object(text, json_type="dict"):
    """
    Extracts a JSON object from a text string.

    Parameters:
    - text (str): The text containing the JSON data.
    - json_type (str): The type of JSON structure to look for ("dict" or "list").

    Returns:
    - dict or list: The extracted JSON object, or None if parsing fails.
    """
    try:
        if "//" in text:
            # Remove comments starting with //
            text = re.sub(r'//.*', '', text)
        if "# " in text:
            # Remove comments starting with #
            text = re.sub(r'#.*', '', text)
        # Try to parse the entire text as JSON
        return json.loads(text)
    except json.JSONDecodeError:
        pass  # Not a valid JSON, proceed to extract from text

    # Define patterns for extracting JSON objects or arrays
    json_pattern = r"({.*?})" if json_type == "dict" else r"(\[.*?\])"

    # Search for JSON enclosed in code blocks first
    code_block_pattern = r"```json\s*(.*?)\s*```"
    code_block_match = re.search(code_block_pattern, text, re.DOTALL)
    if code_block_match:
        json_str = code_block_match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass  # Failed to parse JSON inside code block

    # Fallback to searching the entire text
    matches = re.findall(json_pattern, text, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue  # Try the next match

    # If all attempts fail, return None
    return None

########################


@dataclass
class InfoPool:
    """Keeping track of all information across the agents."""

    # User input / accumulated knowledge
    instruction: str = ""
    tips: str = ""
    shortcuts: dict = field(default_factory=dict)

    # Perception
    width: int = 1080
    height: int = 2340
    perception_infos_pre: list = field(default_factory=list) # List of clickable elements pre action
    keyboard_pre: bool = False # keyboard status pre action
    perception_infos_post: list = field(default_factory=list) # List of clickable elements post action
    keyboard_post: bool = False # keyboard status post action

    # Working memory
    summary_history: list = field(default_factory=list)  # List of action descriptions
    action_history: list = field(default_factory=list)  # List of actions
    action_outcomes: list = field(default_factory=list)  # List of action outcomes
    error_descriptions: list = field(default_factory=list)

    last_summary: str = ""  # Last action description
    last_action: str = ""  # Last action
    last_action_thought: str = ""  # Last action thought
    important_notes: str = ""
    
    error_flag_plan: bool = False # if an error is not solved for multiple attempts with the executor
    error_description_plan: bool = False # explanation of the error for modifying the plan

    # Planning
    plan: str = ""
    progress_status: str = ""
    progress_status_history: list = field(default_factory=list)
    finish_thought: str = ""
    current_subgoal: str = ""
    prev_subgoal: str = ""
    err_to_manager_thresh: int = 2

    # future tasks
    future_tasks: list = field(default_factory=list)


class BaseAgent(ABC):
    @abstractmethod
    def init_chat(self) -> list:
        pass
    @abstractmethod
    def get_prompt(self, info_pool: InfoPool) -> str:
        pass
    @abstractmethod
    def parse_response(self, response: str) -> dict:
        pass


class Manager(BaseAgent):

    def init_chat(self):
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant for operating mobile phones. Your goal is to track progress and devise high-level plans to achieve the user's requests. Think as if you are a human user operating the phone."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### User Instruction ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        if info_pool.plan == "":
            # first time planning
            prompt += "---\n"
            prompt += "Think step by step and make an high-level plan to achieve the user's instruction. If the request is complex, break it down into subgoals. If the request involves exploration, include concrete subgoals to quantify the investigation steps. The screenshot displays the starting state of the phone.\n\n"
            
            if info_pool.shortcuts != {}:
                prompt += "### Available Shortcuts from Past Experience ###\n"
                prompt += "We additionally provide some shortcut functionalities based on past experience. These shortcuts are predefined sequences of operations that might make the plan more efficient. Each shortcut includes a precondition specifying when it is suitable for use. If your plan implies the use of certain shortcuts, ensure that the precondition is fulfilled before using them. Note that you don't necessarily need to include the names of these shortcuts in your high-level plan; they are provided as a reference.\n"
                for shortcut, value in info_pool.shortcuts.items():
                    prompt += f"- {shortcut}: {value['description']} | Precondition: {value['precondition']}\n"
                prompt += "\n"
            prompt += "---\n"

            prompt += "Provide your output in the following format which contains three parts:\n\n"
            prompt += "### Thought ###\n"
            prompt += "A detailed explanation of your rationale for the plan and subgoals.\n\n"
            prompt += "### Plan ###\n"
            prompt += "1. first subgoal\n"
            prompt += "2. second subgoal\n"
            prompt += "...\n\n"
            prompt += "### Current Subgoal ###\n"
            prompt += "The first subgoal you should work on.\n\n"
        else:
            # continue planning
            prompt += "### Current Plan ###\n"
            prompt += f"{info_pool.plan}\n\n"
            prompt += "### Previous Subgoal ###\n"
            prompt += f"{info_pool.current_subgoal}\n\n"
            prompt += f"### Progress Status ###\n"
            prompt += f"{info_pool.progress_status}\n\n"
            prompt += "### Important Notes ###\n"
            if info_pool.important_notes != "":
                prompt += f"{info_pool.important_notes}\n\n"
            else:
                prompt += "No important notes recorded.\n\n"
            if info_pool.error_flag_plan:
                prompt += "### Potentially Stuck! ###\n"
                prompt += "You have encountered several failed attempts. Here are some logs:\n"
                k = info_pool.err_to_manager_thresh
                recent_actions = info_pool.action_history[-k:]
                recent_summaries = info_pool.summary_history[-k:]
                recent_err_des = info_pool.error_descriptions[-k:]
                for i, (act, summ, err_des) in enumerate(zip(recent_actions, recent_summaries, recent_err_des)):
                    prompt += f"- Attempt: Action: {act} | Description: {summ} | Outcome: Failed | Feedback: {err_des}\n"

            prompt += "---\n"
            prompt += "The sections above provide an overview of the plan you are following, the current subgoal you are working on, the overall progress made, and any important notes you have recorded. The screenshot displays the current state of the phone.\n"
            prompt += "Carefully assess the current status to determine if the task has been fully completed. If the user's request involves exploration, ensure you have conducted sufficient investigation. If you are confident that no further actions are required, mark the task as \"Finished\" in your output. If the task is not finished, outline the next steps. If you are stuck with errors, think step by step about whether the overall plan needs to be revised to address the error.\n"
            prompt += "NOTE: If the current situation prevents proceeding with the original plan or requires clarification from the user, make reasonable assumptions and revise the plan accordingly. Act as though you are the user in such cases.\n\n"

            if info_pool.shortcuts != {}:
                prompt += "### Available Shortcuts from Past Experience ###\n"
                prompt += "We additionally provide some shortcut functionalities based on past experience. These shortcuts are predefined sequences of operations that might make the plan more efficient. Each shortcut includes a precondition specifying when it is suitable for use. If your plan implies the use of certain shortcuts, ensure that the precondition is fulfilled before using them. Note that you don't necessarily need to include the names of these shortcuts in your high-level plan; they are provided only as a reference.\n"
                for shortcut, value in info_pool.shortcuts.items():
                    prompt += f"- {shortcut}: {value['description']} | Precondition: {value['precondition']}\n"
                prompt += "\n"
            
            prompt += "---\n"
            prompt += "Provide your output in the following format, which contains three parts:\n\n"
            prompt += "### Thought ###\n"
            prompt += "Provide a detailed explanation of your rationale for the plan and subgoals.\n\n"
            prompt += "### Plan ###\n"
            prompt += "If an update is required for the high-level plan, provide the updated plan here. Otherwise, keep the current plan and copy it here.\n\n"
            prompt += "### Current Subgoal ###\n"
            prompt += "The next subgoal to work on. If the previous subgoal is not yet complete, copy it here. If all subgoals are completed, write \"Finished\".\n"
        return prompt

    def parse_response(self, response: str) -> dict:
        thought = response.split("### Thought ###")[-1].split("### Plan ###")[0].replace("\n", " ").replace("  ", " ").strip()
        plan = response.split("### Plan ###")[-1].split("### Current Subgoal ###")[0].replace("\n", " ").replace("  ", " ").strip()
        current_subgoal = response.split("### Current Subgoal ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        return {"thought": thought, "plan": plan, "current_subgoal": current_subgoal}


# name: {arguments: [argument_keys], description: description}
ATOMIC_ACTION_SIGNITURES = {
    "Open_App": {
        "arguments": ["app_name"],
        "description": lambda info: "If the current screen is Home or App screen, you can use this action to open the app named \"app_name\" on the visible on the current screen."
    },
    "Tap": {
        "arguments": ["x", "y"],
        "description": lambda info: "Tap the position (x, y) in current screen."
    },
    "Swipe": {
        "arguments": ["x1", "y1", "x2", "y2"],
        "description": lambda info: f"Swipe from position (x1, y1) to position (x2, y2). To swipe up or down to review more content, you can adjust the y-coordinate offset based on the desired scroll distance. For example, setting x1 = x2 = {int(0.5 * info.width)}, y1 = {int(0.5 * info.height)}, and y2 = {int(0.1 * info.height)} will swipe upwards to review additional content below. To swipe left or right in the App switcher screen to choose between open apps, set the x-coordinate offset to at least {int(0.5 * info.width)}."
    },
    "Type": {
        "arguments": ["text"],
        "description": lambda info: "Type the \"text\" in an input box."
    },
    "Enter": {
        "arguments": [],
        "description": lambda info: "Press the Enter key after typing (useful for searching)."
    },
    "Switch_App": {
        "arguments": [],
        "description": lambda info: "Show the App switcher for switching between opened apps."
    },
    "Back": {
        "arguments": [],
        "description": lambda info: "Return to the previous state."
    },
    "Home": {
        "arguments": [],
        "description": lambda info: "Return to home page."
    },
    "Wait": {
        "arguments": [],
        "description": lambda info: "Wait for 10 seconds to give more time for a page loading."
    }
}

INIT_SHORTCUTS = {
    "Tap_Type_and_Enter": {
        "name": "Tap_Type_and_Enter",
        "arguments": ["x", "y", "text"],
        "description": "Tap an input box at position (x, y), Type the \"text\", and then perform the Enter operation. Very useful for searching and sending messages!",
        "precondition": "There is a text input box on the screen with no previously entered content.",
        "atomic_action_sequence":[
            {"name": "Tap", "arguments_map": {"x":"x", "y":"y"}},
            {"name": "Type", "arguments_map": {"text":"text"}},
            {"name": "Enter", "arguments_map": {}}
        ]
    }
}


class DAGAwareManager(BaseAgent):

    def init_chat(self):
        operation_history = []
        system_prompt = "You are a helpful AI assistant for operating mobile apps using predefined intents. Your goal is to track progress and devise high-level plans using the available intents in the app's navigation graph."
        operation_history.append(["system", [{"type": "text", "text": system_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        """生成规划提示 - 包含明确的完成指令"""
        try:
            # 基础信息
            prompt_parts = []
            prompt_parts.append("### User Instruction ###")

            instruction_text = "No instruction provided"
            if hasattr(info_pool, 'instruction'):
                instruction_text = str(info_pool.instruction)
            prompt_parts.append(instruction_text)
            prompt_parts.append("")

            # 获取DAG相关信息
            dag_info = self._get_dag_info(info_pool)

            # 检查是否有现有计划
            current_plan = ""
            if hasattr(info_pool, 'plan'):
                current_plan = str(info_pool.plan)

            if current_plan == "":
                # 首次规划
                first_plan_prompt = self._get_first_plan_prompt(info_pool, dag_info)
                prompt_parts.append(first_plan_prompt)
            else:
                # 继续规划
                continued_plan_prompt = self._get_continued_plan_prompt(info_pool, dag_info)
                prompt_parts.append(continued_plan_prompt)

            # 添加明确的完成指令说明
            prompt_parts.append("---")
            prompt_parts.append("### IMPORTANT: Task Completion Instructions ###")
            prompt_parts.append("When the entire task is COMPLETELY finished and all user requirements are satisfied:")
            prompt_parts.append("- Set 'Current Subgoal' to: '### TASK_COMPLETED ###'")
            prompt_parts.append("- In 'Thought', explain why the task is completed")
            prompt_parts.append("- In 'Plan', summarize what was accomplished")
            prompt_parts.append("")
            prompt_parts.append(
                "DO NOT use this completion marker unless ALL aspects of the user instruction are fully satisfied.")
            prompt_parts.append("")

            return "\n".join(prompt_parts)

        except Exception as e:
            print(f"Error in get_prompt: {e}")
            return "Please create a plan to complete this task."

    def _get_first_plan_prompt(self, info_pool: InfoPool, dag_info: dict) -> str:
        """生成首次规划的提示"""
        try:
            prompt_parts = []
            prompt_parts.append("### App Navigation Graph Information ###")

            # 安全地获取DAG信息
            current_page = "Unknown"
            if 'current_page' in dag_info:
                current_page = str(dag_info['current_page'])

            available_intents = []
            if 'available_intents' in dag_info:
                available_intents = dag_info['available_intents']

            target_page = dag_info.get('target_page')
            shortest_path = dag_info.get('shortest_path')

            prompt_parts.append(f"Current Page: {current_page}")
            prompt_parts.append(f"Available Intents: {', '.join([str(i) for i in available_intents])}")

            if target_page:
                prompt_parts.append(f"Target Page: {target_page}")
                if shortest_path:
                    prompt_parts.append(f"Shortest Path: {' -> '.join([str(p) for p in shortest_path])}")

            prompt_parts.append("---")
            prompt_parts.append(
                "Think step by step and make a high-level plan using the available intents in the app's navigation graph.")
            prompt_parts.append("")

            # 安全地添加快捷方式信息
            shortcuts_prompt = self._get_safe_shortcuts_prompt(info_pool)
            if shortcuts_prompt:
                prompt_parts.append(shortcuts_prompt)

            # 添加意图详细信息
            intents_prompt = self._get_intents_prompt(dag_info)
            if intents_prompt:
                prompt_parts.append(intents_prompt)

            prompt_parts.append("---")
            prompt_parts.append("Provide your output in the following format which contains three parts:")
            prompt_parts.append("")
            prompt_parts.append("### Thought ###")
            prompt_parts.append("A detailed explanation of your rationale for the plan.")
            prompt_parts.append("")
            prompt_parts.append("### Plan ###")
            prompt_parts.append("1. first subgoal (mention which intent to use)")
            prompt_parts.append("2. second subgoal (mention which intent to use)")
            prompt_parts.append("...")
            prompt_parts.append("")
            prompt_parts.append("### Current Subgoal ###")
            prompt_parts.append("The first subgoal you should work on, including the specific intent to execute.")
            prompt_parts.append("")

            return "\n".join(prompt_parts)

        except Exception as e:
            print(f"Error in _get_first_plan_prompt: {e}")
            return "Please create a plan to complete the task."

    def _get_continued_plan_prompt(self, info_pool: InfoPool, dag_info: dict) -> str:
        """生成继续规划的提示"""
        try:
            prompt_parts = []
            prompt_parts.append("### Current State in App Navigation ###")

            # 安全地获取DAG信息
            current_page = dag_info.get('current_page', 'Unknown')
            available_intents = dag_info.get('available_intents', [])

            prompt_parts.append(f"Current Page: {current_page}")
            prompt_parts.append(f"Available Intents: {', '.join(available_intents)}")

            # 安全地获取其他属性
            current_plan = getattr(info_pool, 'plan', 'No plan')
            current_subgoal = getattr(info_pool, 'current_subgoal', 'No subgoal')
            progress_status = getattr(info_pool, 'progress_status', 'No progress status')
            important_notes = getattr(info_pool, 'important_notes', '')
            error_flag_plan = getattr(info_pool, 'error_flag_plan', False)

            prompt_parts.append("### Current Plan ###")
            prompt_parts.append(f"{current_plan}")
            prompt_parts.append("")
            prompt_parts.append("### Previous Subgoal ###")
            prompt_parts.append(f"{current_subgoal}")
            prompt_parts.append("")
            prompt_parts.append("### Progress Status ###")
            prompt_parts.append(f"{progress_status}")
            prompt_parts.append("")
            prompt_parts.append("### Important Notes ###")
            if important_notes != "":
                prompt_parts.append(f"{important_notes}")
            else:
                prompt_parts.append("No important notes recorded.")
            prompt_parts.append("")

            if error_flag_plan:
                error_feedback = self._get_error_feedback_prompt(info_pool)
                prompt_parts.append(error_feedback)

            # 安全地添加快捷方式信息
            shortcuts_prompt = self._get_safe_shortcuts_prompt(info_pool)
            prompt_parts.append(shortcuts_prompt)

            # 添加意图详细信息
            intents_prompt = self._get_intents_prompt(dag_info)
            prompt_parts.append(intents_prompt)

            prompt_parts.append("---")
            prompt_parts.append("Carefully assess the current status using the app navigation graph.")
            prompt_parts.append("")

            prompt_parts.append("---")
            prompt_parts.append("Provide your output in the following format, which contains three parts:")
            prompt_parts.append("")
            prompt_parts.append("### Thought ###")
            prompt_parts.append("Provide a detailed explanation of your rationale.")
            prompt_parts.append("")
            prompt_parts.append("### Plan ###")
            prompt_parts.append("If an update is required for the high-level plan, provide the updated plan here.")
            prompt_parts.append("")
            prompt_parts.append("### Current Subgoal ###")
            prompt_parts.append("The next subgoal to work on, including the specific intent to execute.")
            prompt_parts.append("")

            return "\n".join(prompt_parts)

        except Exception as e:
            print(f"Error in _get_continued_plan_prompt: {e}")
            return "Please continue with the current plan."

    def _get_error_feedback_prompt(self, info_pool: InfoPool) -> str:
        """生成错误反馈提示"""
        prompt_parts = []
        prompt_parts.append("### Recent Errors Detected ###")
        prompt_parts.append("Multiple consecutive failures detected. Please re-evaluate your approach.")

        # 添加最近的动作结果
        if hasattr(info_pool, 'action_outcomes') and info_pool.action_outcomes:
            recent_outcomes = info_pool.action_outcomes[-3:]  # 最近3个结果
            prompt_parts.append(f"Recent action outcomes: {recent_outcomes}")

        prompt_parts.append("Consider alternative strategies or verify if the current approach is correct.")
        prompt_parts.append("")
        return "\n".join(prompt_parts)

    def _get_safe_shortcuts_prompt(self, info_pool: InfoPool) -> str:
        """安全地添加快捷方式信息"""
        try:
            prompt_parts = []

            # 检查shortcuts的类型和内容
            shortcuts = {}
            if hasattr(info_pool, 'shortcuts'):
                shortcuts_obj = info_pool.shortcuts
                if isinstance(shortcuts_obj, dict):
                    shortcuts = shortcuts_obj

            # 如果是字典且不为空
            if shortcuts:
                prompt_parts.append("### Available Shortcuts from Past Experience ###")
                for shortcut_name, value in shortcuts.items():
                    shortcut_name_str = str(shortcut_name)
                    if isinstance(value, dict):
                        description = value.get('description', 'No description')
                        precondition = value.get('precondition', 'No precondition')
                        prompt_parts.append(f"- {shortcut_name_str}: {description} | Precondition: {precondition}")
                    else:
                        # 如果value不是字典，直接转换为字符串
                        prompt_parts.append(f"- {shortcut_name_str}: {str(value)}")
                prompt_parts.append("")

            return "\n".join(prompt_parts)

        except Exception as e:
            print(f"Error in _get_safe_shortcuts_prompt: {e}")
            return ""

    def _get_intents_prompt(self, dag_info: dict) -> str:
        """添加意图详细信息"""
        try:
            prompt_parts = []
            prompt_parts.append("### Available Intents Details ###")

            available_intents = dag_info.get('available_intents', [])
            intent_details = dag_info.get('intent_details', {})

            for intent_name in available_intents:
                intent_name_str = str(intent_name)
                intent = intent_details.get(intent_name, {})

                # 安全地获取描述信息
                description = "No description"
                if hasattr(intent, 'description'):
                    description = intent.description
                elif isinstance(intent, dict) and 'description' in intent:
                    description = intent['description']

                line = f"- {intent_name_str}: {description}"

                # 安全地获取参数信息
                parameters = []
                if hasattr(intent, 'parameters'):
                    parameters = intent.parameters
                elif isinstance(intent, dict) and 'parameters' in intent:
                    parameters = intent['parameters']

                if parameters:
                    param_list = []
                    for p in parameters:
                        param_name = "unknown"
                        param_type = "unknown"

                        # 安全地获取参数名称和类型
                        if hasattr(p, 'name'):
                            param_name = str(p.name)
                        elif isinstance(p, dict) and 'name' in p:
                            param_name = str(p['name'])

                        if hasattr(p, 'type'):
                            param_type = str(p.type)
                        elif isinstance(p, dict) and 'type' in p:
                            param_type = str(p['type'])

                        param_list.append(f"{param_name}({param_type})")

                    param_desc = ", ".join(param_list)
                    line += f" | Parameters: {param_desc}"

                prompt_parts.append(line)

            prompt_parts.append("")
            return "\n".join(prompt_parts)

        except Exception as e:
            print(f"Error in _get_intents_prompt: {e}")
            return ""

    def _get_dag_info(self, info_pool: InfoPool) -> dict:
        """从info_pool中提取DAG相关信息"""
        dag_info = {
            'current_page': 'Unknown',
            'available_intents': [],
            'target_page': None,
            'shortest_path': None,
            'intent_details': {}
        }

        try:
            # 从info_pool的current_state获取当前页面信息
            if hasattr(info_pool, 'current_state') and info_pool.current_state:
                current_state = info_pool.current_state
                if isinstance(current_state, dict):
                    dag_info['current_page'] = current_state.get('current_page', 'Unknown')
                    dag_info['available_intents'] = current_state.get('available_intents', [])

            # 从DAG管理器获取更多信息
            if (hasattr(info_pool, 'dag_manager') and info_pool.dag_manager and
                    hasattr(info_pool, 'target_package') and info_pool.target_package):

                app_manager = info_pool.dag_manager.get_app_manager(info_pool.target_package)
                if app_manager:
                    # 获取目标页面
                    target_page = self._analyze_target_from_instruction(
                        getattr(info_pool, 'instruction', ''),
                        app_manager
                    )
                    dag_info['target_page'] = target_page

                    # 获取最短路径
                    current_page = dag_info['current_page']
                    if current_page != 'Unknown' and target_page:
                        shortest_path = app_manager.find_shortest_path(current_page, target_page)
                        dag_info['shortest_path'] = shortest_path

                    # 获取意图详细信息
                    for intent_name in dag_info['available_intents']:
                        if hasattr(app_manager, 'intents') and intent_name in app_manager.intents:
                            intent_obj = app_manager.intents[intent_name]
                            # 将 Intent 对象转换为字典格式
                            dag_info['intent_details'][intent_name] = {
                                'description': getattr(intent_obj, 'description', 'No description'),
                                'parameters': getattr(intent_obj, 'parameters', []),
                                'example_adb_cmd': getattr(intent_obj, 'example_adb_cmd', 'No example')
                            }

        except Exception as e:
            print(f"Error in _get_dag_info: {e}")

        return dag_info

    def _analyze_target_from_instruction(self, instruction: str, app_manager) -> str:
        """从指令分析目标页面"""
        try:
            if not instruction or not app_manager:
                return "MainPage"

            instruction_text = str(instruction).lower()
            package_name = str(app_manager.package_name)

            # 根据应用类型和指令内容推断目标页面
            if "org.schabi.newpipe" in package_name:
                if any(word in instruction_text for word in ['search', 'find']):
                    return "SearchPage"
                elif any(word in instruction_text for word in ['video', 'watch']):
                    return "VideoPage"
                elif any(word in instruction_text for word in ['channel', 'subscribe']):
                    return "ChannelPage"
                elif any(word in instruction_text for word in ['playlist']):
                    return "PlaylistPage"

            return "MainPage"

        except Exception as e:
            print(f"Error in _analyze_target_from_instruction: {e}")
            return "MainPage"

    def parse_response(self, response: str) -> dict:
        """解析响应"""
        try:
            response_text = str(response)

            # 提取思考部分
            thought = "No thought provided."
            if "### Thought ###" in response_text:
                parts = response_text.split("### Thought ###")
                if len(parts) > 1:
                    thought_part = parts[1]
                    if "### Plan ###" in thought_part:
                        thought = thought_part.split("### Plan ###")[0].strip()
                    else:
                        thought = thought_part.strip()

            # 提取计划部分
            plan = "No plan provided."
            if "### Plan ###" in response_text:
                parts = response_text.split("### Plan ###")
                if len(parts) > 1:
                    plan_part = parts[1]
                    if "### Current Subgoal ###" in plan_part:
                        plan = plan_part.split("### Current Subgoal ###")[0].strip()
                    else:
                        plan = plan_part.strip()

            # 提取当前子目标部分
            current_subgoal = "No subgoal specified."
            if "### Current Subgoal ###" in response_text:
                parts = response_text.split("### Current Subgoal ###")
                if len(parts) > 1:
                    current_subgoal = parts[1].strip()

            # 清理文本
            thought = thought.replace("\n", " ").replace("  ", " ").strip()
            plan = plan.replace("\n", " ").replace("  ", " ").strip()
            current_subgoal = current_subgoal.replace("\n", " ").replace("  ", " ").strip()

            return {
                "thought": thought,
                "plan": plan,
                "current_subgoal": current_subgoal
            }

        except Exception as e:
            print(f"Error parsing manager response: {e}")
            return {
                "thought": "Error in parsing response",
                "plan": "1. Handle parsing error\n2. Continue with default plan",
                "current_subgoal": "Recover from parsing error"
            }



class Operator(BaseAgent):
    def __init__(self, adb_path):
        self.adb = adb_path

    def init_chat(self):
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant for operating mobile phones. Your goal is to choose the correct actions to complete the user's instruction. Think as if you are a human user operating the phone."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### User Instruction ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        prompt += "### Overall Plan ###\n"
        prompt += f"{info_pool.plan}\n\n"

        prompt += "### Progress Status ###\n"
        if info_pool.progress_status != "":
            prompt += f"{info_pool.progress_status}\n\n"
        else:
            prompt += "No progress yet.\n\n"

        prompt += "### Current Subgoal ###\n"
        prompt += f"{info_pool.current_subgoal}\n\n"

        prompt += "### Screen Information ###\n"
        prompt += (
            f"The attached image is a screenshot showing the current state of the phone. "
            f"Its width and height are {info_pool.width} and {info_pool.height} pixels, respectively.\n"
        )
        prompt += (
            "To help you better understand the content in this screenshot, we have extracted positional information for the text elements and icons, including interactive elements such as search bars. "
            "The format is: (coordinates; content). The coordinates are [x, y], where x represents the horizontal pixel position (from left to right) "
            "and y represents the vertical pixel position (from top to bottom)."
        )
        prompt += "The extracted information is as follows:\n"

        for clickable_info in info_pool.perception_infos_pre:
            if clickable_info['text'] != "" and clickable_info['text'] != "icon: None" and clickable_info['coordinates'] != (0, 0):
                prompt += f"{clickable_info['coordinates']}; {clickable_info['text']}\n"
        prompt += "\n"
        prompt += (
            "Note that a search bar is often a long, rounded rectangle. If no search bar is presented and you want to perform a search, you may need to tap a search button, which is commonly represented by a magnifying glass.\n"
            "Also, the information above might not be entirely accurate. "
            "You should combine it with the screenshot to gain a better understanding."
        )
        prompt += "\n\n"

        prompt += "### Keyboard status ###\n"
        if info_pool.keyboard_pre:
            prompt += "The keyboard has been activated and you can type."
        else:
            prompt += "The keyboard has not been activated and you can\'t type."
        prompt += "\n\n"

        if info_pool.tips != "":
            prompt += "### Tips ###\n"
            prompt += "From previous experience interacting with the device, you have collected the following tips that might be useful for deciding what to do next:\n"
            prompt += f"{info_pool.tips}\n\n"

        prompt += "### Important Notes ###\n"
        if info_pool.important_notes != "":
            prompt += "Here are some potentially important content relevant to the user's request you already recorded:\n"
            prompt += f"{info_pool.important_notes}\n\n"
        else:
            prompt += "No important notes recorded.\n\n"

        prompt += "---\n"
        prompt += "Carefully examine all the information provided above and decide on the next action to perform. If you notice an unsolved error in the previous action, think as a human user and attempt to rectify them. You must choose your action from one of the atomic actions or the shortcuts. The shortcuts are predefined sequences of actions that can be used to speed up the process. Each shortcut has a precondition specifying when it is suitable to use. If you plan to use a shortcut, ensure the current phone state satisfies its precondition first.\n\n"
        
        prompt += "#### Atomic Actions ####\n"
        prompt += "The atomic action functions are listed in the format of `name(arguments): description` as follows:\n"

        if info_pool.keyboard_pre:
            for action, value in ATOMIC_ACTION_SIGNITURES.items():
                prompt += f"- {action}({', '.join(value['arguments'])}): {value['description'](info_pool)}\n"
        else:
            for action, value in ATOMIC_ACTION_SIGNITURES.items():
                if "Type" not in action:
                    prompt += f"- {action}({', '.join(value['arguments'])}): {value['description'](info_pool)}\n"
            prompt += "NOTE: Unable to type. The keyboard has not been activated. To type, please activate the keyboard by tapping on an input box or using a shortcut, which includes tapping on an input box first.”\n"
        
        prompt += "\n"
        prompt += "#### Shortcuts ####\n"
        if info_pool.shortcuts != {}:
            prompt += "The shortcut functions are listed in the format of `name(arguments): description | Precondition: precondition` as follows:\n"
            for shortcut, value in info_pool.shortcuts.items():
                prompt += f"- {shortcut}({', '.join(value['arguments'])}): {value['description']} | Precondition: {value['precondition']}\n"
        else:
            prompt += "No shortcuts are available.\n"
        prompt += "\n"

        prompt += "### Latest Action History ###\n"
        if info_pool.action_history != []:
            prompt += "Recent actions you took previously and whether they were successful:\n"
            num_actions = min(5, len(info_pool.action_history))
            latest_actions = info_pool.action_history[-num_actions:]
            latest_summary = info_pool.summary_history[-num_actions:]
            latest_outcomes = info_pool.action_outcomes[-num_actions:]
            error_descriptions = info_pool.error_descriptions[-num_actions:]
            action_log_strs = []
            for act, summ, outcome, err_des in zip(latest_actions, latest_summary, latest_outcomes, error_descriptions):
                if outcome == "A":
                    action_log_str = f"Action: {act} | Description: {summ} | Outcome: Successful\n"
                else:
                    action_log_str = f"Action: {act} | Description: {summ} | Outcome: Failed | Feedback: {err_des}\n"
                prompt += action_log_str
                action_log_strs.append(action_log_str)
            if latest_outcomes[-1] == "C" and "Tap" in action_log_strs[-1] and "Tap" in action_log_strs[-2]:
                prompt += "\nHINT: If multiple Tap actions failed to make changes to the screen, consider using a \"Swipe\" action to view more content or use another way to achieve the current subgoal."
            
            prompt += "\n"
        else:
            prompt += "No actions have been taken yet.\n\n"

        prompt += "---\n"
        prompt += "Provide your output in the following format, which contains three parts:\n"
        prompt += "### Thought ###\n"
        prompt += "Provide a detailed explanation of your rationale for the chosen action. IMPORTANT: If you decide to use a shortcut, first verify that its precondition is met in the current phone state. For example, if the shortcut requires the phone to be at the Home screen, check whether the current screenshot shows the Home screen. If not, perform the appropriate atomic actions instead.\n\n"

        prompt += "### Action ###\n"
        prompt += "Choose only one action or shortcut from the options provided. IMPORTANT: Do NOT return invalid actions like null or stop. Do NOT repeat previously failed actions.\n"
        prompt += "Use shortcuts whenever possible to expedite the process, but make sure that the precondition is met.\n"
        prompt += "You must provide your decision using a valid JSON format specifying the name and arguments of the action. For example, if you choose to tap at position (100, 200), you should write {\"name\":\"Tap\", \"arguments\":{\"x\":100, \"y\":100}}. If an action does not require arguments, such as Home, fill in null to the \"arguments\" field. Ensure that the argument keys match the action function's signature exactly.\n\n"
        
        prompt += "### Description ###\n"
        prompt += "A brief description of the chosen action and the expected outcome."
        return prompt

    def execute_atomic_action(self, action: str, arguments: dict, **kwargs) -> None:
        adb_path = self.adb
        
        if "Open_App".lower() == action.lower():
            screenshot_file = kwargs["screenshot_file"]
            ocr_detection = kwargs["ocr_detection"]
            ocr_recognition = kwargs["ocr_recognition"]
            app_name = arguments["app_name"].strip()
            text, coordinate = ocr(screenshot_file, ocr_detection, ocr_recognition)
            for ti in range(len(text)):
                if app_name == text[ti]:
                    name_coordinate = [int((coordinate[ti][0] + coordinate[ti][2])/2), int((coordinate[ti][1] + coordinate[ti][3])/2)]
                    tap(adb_path, name_coordinate[0], name_coordinate[1]- int(coordinate[ti][3] - coordinate[ti][1]))# 
                    break
            if app_name in ['Fandango', 'Walmart', 'Best Buy']:
                # additional wait time for app loading
                time.sleep(10)
            time.sleep(10)
        
        elif "Tap".lower() == action.lower():
            x, y = int(arguments["x"]), int(arguments["y"])
            tap(adb_path, x, y)
            time.sleep(5)
        
        elif "Swipe".lower() == action.lower():
            x1, y1, x2, y2 = int(arguments["x1"]), int(arguments["y1"]), int(arguments["x2"]), int(arguments["y2"])
            swipe(adb_path, x1, y1, x2, y2)
            time.sleep(5)
            
        elif "Type".lower() == action.lower():
            text = arguments["text"]
            type(adb_path, text)
            time.sleep(3)

        elif "Enter".lower() == action.lower():
            enter(adb_path)
            time.sleep(10)

        elif "Back".lower() == action.lower():
            back(adb_path)
            time.sleep(3)
        
        elif "Home".lower() == action.lower():
            home(adb_path)
            time.sleep(3)
        
        elif "Switch_App".lower() == action.lower():
            switch_app(adb_path)
            time.sleep(3)
        
        elif "Wait".lower() == action.lower():
            time.sleep(10)
        
    def execute(self, action_str: str, info_pool: InfoPool, screenshot_log_dir=None, iter="", **kwargs) -> None:
        action_object = extract_json_object(action_str)
        if action_object is None:
            print("Error! Invalid JSON for executing action: ", action_str)
            return None, 0, None
        action, arguments = action_object["name"], action_object["arguments"]
        action = action.strip()

        # execute atomic action
        if action in ATOMIC_ACTION_SIGNITURES:
            print("Executing atomic action: ", action, arguments)
            self.execute_atomic_action(action, arguments, info_pool=info_pool, **kwargs)
            if screenshot_log_dir is not None:
                time.sleep(1)
                screenshot_file = os.path.join(screenshot_log_dir, f"{iter}__{action.replace(' ', '')}.png")
                save_screenshot_to_file(self.adb, screenshot_file)
            return action_object, 1, None # number of atomic actions executed
        # execute shortcut
        elif action in info_pool.shortcuts:
            print("Executing shortcut: ", action)
            shortcut = info_pool.shortcuts[action]
            for i, atomic_action in enumerate(shortcut["atomic_action_sequence"]):
                try:
                    atomic_action_name = atomic_action["name"]
                    if atomic_action["arguments_map"] is None or len(atomic_action["arguments_map"]) == 0:
                        atomic_action_args = None
                    else:
                        atomic_action_args = {}
                        for atomic_arg_key, value in atomic_action["arguments_map"].items():
                            if value in arguments: # if the mapped key is in the shortcut arguments
                                atomic_action_args[atomic_arg_key] = arguments[value]
                            else: # if not: the values are directly passed
                                atomic_action_args[atomic_arg_key] = value
                    print(f"\t Executing sub-step {i}:", atomic_action_name, atomic_action_args, "...")
                    self.execute_atomic_action(atomic_action_name, atomic_action_args, info_pool=info_pool, **kwargs)
                    # log screenshot during shortcut execution
                    if screenshot_log_dir is not None:
                        time.sleep(1)
                        screenshot_file = os.path.join(screenshot_log_dir, f"{iter}__{action.replace(' ', '')}__{i}-{atomic_action_name.replace(' ', '')}.png")
                        save_screenshot_to_file(self.adb, screenshot_file)
                        
                except Exception as e:
                    e += f"\nError in executing step {i}: {atomic_action_name} {atomic_action_args}"
                    print("Error in executing shortcut: ", action, e)
                    return action_object, i, e
            return action_object, len(shortcut["atomic_action_sequence"]), None
        else:
            if action.lower() in ["null", "none", "finish", "exit", "stop"]:
                print("Agent choose to finish the task. Action: ", action)
            else:
                print("Error! Invalid action name: ", action)
            info_pool.finish_thought = info_pool.last_action_thought
            return None, 0, None

    def parse_response(self, response: str) -> dict:
        thought = response.split("### Thought ###")[-1].split("### Action ###")[0].replace("\n", " ").replace("  ", " ").strip()
        action = response.split("### Action ###")[-1].split("### Description ###")[0].replace("\n", " ").replace("  ", " ").strip()
        description = response.split("### Description ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        return {"thought": thought, "action": action, "description": description}




class DAGAwareOperator(BaseAgent):
    def __init__(self, adb_path, dag_manager: MultiAppIntentManager = None, target_package: str = None):
        self.adb = adb_path
        self.dag_manager = dag_manager
        self.target_package = target_package
        self.executor = ADBIntentExecutor(dag_manager) if dag_manager else None

    def init_chat(self):
        operation_history = []
        system_prompt = "You are a helpful AI assistant for operating mobile apps using predefined intents. Your goal is to choose the correct intents to complete the user's instruction based on the app's navigation structure."
        operation_history.append(["system", [{"type": "text", "text": system_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### User Instruction ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        prompt += "### Overall Plan ###\n"
        prompt += f"{info_pool.plan}\n\n"

        prompt += "### Progress Status ###\n"
        if info_pool.progress_status != "":
            prompt += f"{info_pool.progress_status}\n\n"
        else:
            prompt += "No progress yet.\n\n"

        prompt += "### Current Subgoal ###\n"
        prompt += f"{info_pool.current_subgoal}\n\n"

        # 使用DAG状态信息替代屏幕信息
        prompt += "### Current App State ###\n"
        if hasattr(info_pool, 'current_state') and info_pool.current_state:
            current_state = info_pool.current_state
            prompt += f"Current Page: {current_state.get('current_page', 'Unknown')}\n"
            prompt += f"Available Intents: {', '.join(current_state.get('available_intents', []))}\n\n"
        else:
            prompt += "No state information available.\n\n"

        if info_pool.tips != "":
            prompt += "### Tips ###\n"
            prompt += "From previous experience interacting with the device, you have collected the following tips that might be useful for deciding what to do next:\n"
            prompt += f"{info_pool.tips}\n\n"

        prompt += "### Important Notes ###\n"
        if info_pool.important_notes != "":
            prompt += "Here are some potentially important content relevant to the user's request you already recorded:\n"
            prompt += f"{info_pool.important_notes}\n\n"
        else:
            prompt += "No important notes recorded.\n\n"

        prompt += "---\n"
        prompt += "Carefully examine all the information provided above and decide on the next intent to execute. You must choose your action from one of the available intents for the current page. Intents are predefined operations that can perform specific tasks within the app.\n\n"

        # 显示可用的意图
        prompt += "#### Available Intents ####\n"
        available_intents = self._get_available_intents(info_pool)
        if available_intents:
            prompt += "The available intent functions are listed in the format of `name(parameters): description` as follows:\n"
            for intent_name, intent_info in available_intents.items():
                prompt += f"- {intent_name}"
                if intent_info.get('parameters'):
                    param_str = ", ".join([f"{p.name}({p.type})" for p in intent_info['parameters']])
                    prompt += f"({param_str})"
                prompt += f": {intent_info.get('description', 'No description')}\n"
                if intent_info.get('example_adb_cmd'):
                    prompt += f"  Example: {intent_info['example_adb_cmd']}\n"
        else:
            prompt += "No intents are available for the current page. If no intents are available, you may need to navigate to a different page or use basic navigation.\n"
        prompt += "\n"

        # 移除了原子动作作为备选的提示部分

        prompt += "#### Basic Navigation (Fallback Only) ####\n"
        prompt += "Only use these if no intents are available for basic navigation:\n"
        prompt += "- BACK: Go back to the previous page\n"
        prompt += "- HOME: Return to home screen\n"
        prompt += "- WAIT: Wait for page to load\n"
        prompt += "\n"

        prompt += "### Latest Action History ###\n"
        if info_pool.action_history != []:
            prompt += "Recent actions you took previously and whether they were successful:\n"
            num_actions = min(5, len(info_pool.action_history))
            latest_actions = info_pool.action_history[-num_actions:]
            latest_summary = info_pool.summary_history[-num_actions:]
            latest_outcomes = info_pool.action_outcomes[-num_actions:]
            error_descriptions = info_pool.error_descriptions[-num_actions:]
            for act, summ, outcome, err_des in zip(latest_actions, latest_summary, latest_outcomes, error_descriptions):
                if outcome == "A":
                    prompt += f"Action: {act} | Description: {summ} | Outcome: Successful\n"
                else:
                    prompt += f"Action: {act} | Description: {summ} | Outcome: Failed | Feedback: {err_des}\n"
            prompt += "\n"
        else:
            prompt += "No actions have been taken yet.\n\n"

        prompt += "---\n"
        prompt += "Provide your output in the following format, which contains three parts:\n"
        prompt += "### Thought ###\n"
        prompt += "Provide a detailed explanation of your rationale for the chosen intent. Explain why this intent is appropriate for the current subgoal and page.\n\n"

        prompt += "### Action ###\n"
        prompt += "Choose only one intent from the available intents. If no suitable intent is available, use basic navigation (BACK, HOME, WAIT).\n"
        prompt += "You must provide your decision using a valid JSON format specifying the name and arguments of the action. For intents, use the intent name. For example:\n"
        prompt += "For intent: {\"name\":\"SEARCH\", \"arguments\":{\"query\":\"pizza\", \"content_filter\":\"restaurants\"}}\n"
        prompt += "For basic navigation: {\"name\":\"BACK\", \"arguments\":null}\n"
        prompt += "If an action does not require arguments, fill in null to the \"arguments\" field.\n\n"

        prompt += "### Description ###\n"
        prompt += "A brief description of the chosen action and the expected outcome."
        return prompt

    def _get_available_intents(self, info_pool: InfoPool) -> dict:
        """获取当前页面的可用意图 - 修复版本"""
        available_intents = {}

        if (hasattr(info_pool, 'dag_manager') and hasattr(info_pool, 'target_package') and
                info_pool.dag_manager and info_pool.target_package):

            app_manager = info_pool.dag_manager.get_app_manager(info_pool.target_package)
            if app_manager:
                current_page = "Unknown"
                if hasattr(info_pool, 'current_state') and info_pool.current_state:
                    current_page = info_pool.current_state.get('current_page', 'Unknown')

                # 获取当前页面的所有意图
                intents = app_manager.get_available_intents(current_page)
                for intent in intents:
                    # 安全地处理 Intent 对象
                    intent_info = {
                        'description': getattr(intent, 'description', 'No description'),
                        'parameters': getattr(intent, 'parameters', []),
                        'example_adb_cmd': getattr(intent, 'example_adb_cmd', 'No example')
                    }
                    available_intents[intent.name] = intent_info

        return available_intents

    def execute_intent(self, intent_name: str, parameters: dict, **kwargs) -> bool:
        """执行意图"""
        if not self.executor or not self.target_package:
            print(f"Cannot execute intent: missing executor or target package")
            return False

        try:
            return self.executor.execute_intent(self.target_package, intent_name, parameters)
        except Exception as e:
            print(f"Error executing intent {intent_name}: {e}")
            return False

    def execute_basic_navigation(self, action: str, **kwargs) -> bool:
        """执行基本导航操作"""
        adb_path = self.adb

        try:
            if action.upper() == "BACK":
                back(adb_path)
                time.sleep(2)
                return True
            elif action.upper() == "HOME":
                home(adb_path)
                time.sleep(2)
                return True
            elif action.upper() == "WAIT":
                time.sleep(5)
                return True
            else:
                print(f"Unknown basic navigation action: {action}")
                return False
        except Exception as e:
            print(f"Error executing basic navigation {action}: {e}")
            return False

    def execute(self, action_str: str, info_pool: InfoPool, screenshot_log_dir=None, iter="", **kwargs) -> tuple:
        """执行动作 - 只使用意图和基本导航"""
        action_object = extract_json_object(action_str)
        if action_object is None:
            print("Error! Invalid JSON for executing action: ", action_str)
            return None, 0, None

        action, arguments = action_object["name"], action_object["arguments"]
        action = action.strip()

        # 检查是否是意图
        is_intent = self._is_intent_action(action, info_pool)

        # 检查是否是基本导航
        is_basic_nav = action.upper() in ["BACK", "HOME", "WAIT"]

        if is_intent:
            # 执行意图
            print(f"Executing intent: {action} with arguments: {arguments}")
            success = self.execute_intent(action, arguments, **kwargs)

            if screenshot_log_dir is not None:
                time.sleep(1)
                screenshot_file = os.path.join(screenshot_log_dir, f"{iter}__{action.replace(' ', '')}.png")
                save_screenshot_to_file(self.adb, screenshot_file)

            if success:
                return action_object, 1, None
            else:
                error_msg = f"Failed to execute intent {action}"
                print(f"Error: {error_msg}")
                return action_object, 0, error_msg

        elif is_basic_nav:
            # 执行基本导航
            print(f"Executing basic navigation: {action}")
            success = self.execute_basic_navigation(action, **kwargs)

            if screenshot_log_dir is not None:
                time.sleep(1)
                screenshot_file = os.path.join(screenshot_log_dir, f"{iter}__{action.replace(' ', '')}.png")
                save_screenshot_to_file(self.adb, screenshot_file)

            if success:
                return action_object, 1, None
            else:
                error_msg = f"Failed to execute basic navigation {action}"
                print(f"Error: {error_msg}")
                return action_object, 0, error_msg

        else:
            print(f"Error! Invalid action for DAG-aware operator: {action}")
            print("Only intents and basic navigation (BACK, HOME, WAIT) are allowed.")
            info_pool.finish_thought = info_pool.last_action_thought
            return None, 0, f"Invalid action for DAG-aware operator: {action}"

    def _is_intent_action(self, action_name: str, info_pool: InfoPool) -> bool:
        """检查动作是否是意图"""
        if not hasattr(info_pool, 'dag_manager') or not hasattr(info_pool, 'target_package'):
            return False

        if not info_pool.dag_manager or not info_pool.target_package:
            return False

        app_manager = info_pool.dag_manager.get_app_manager(info_pool.target_package)
        if not app_manager:
            return False

        # 检查动作名称是否在应用的意图列表中
        return action_name in app_manager.intents

    def parse_response(self, response: str) -> dict:
        """解析操作员响应"""
        try:
            # 提取思考部分
            thought = "No thought provided."
            if "### Thought ###" in response:
                if "### Action ###" in response:
                    thought = response.split("### Thought ###")[-1].split("### Action ###")[0].strip()
                else:
                    thought = response.split("### Thought ###")[-1].strip()

            # 提取动作部分
            action_str = "No action specified."
            if "### Action ###" in response:
                if "### Description ###" in response:
                    action_str = response.split("### Action ###")[-1].split("### Description ###")[0].strip()
                else:
                    action_str = response.split("### Action ###")[-1].strip()

            # 提取描述部分
            description = "No description provided."
            if "### Description ###" in response:
                description = response.split("### Description ###")[-1].strip()

            return {
                "thought": thought.replace("\n", " ").replace("  ", " ").strip(),
                "action": action_str,
                "description": description.replace("\n", " ").replace("  ", " ").strip()
            }

        except Exception as e:
            print(f"Error parsing operator response: {e}")
            return {
                "thought": "Error in parsing response",
                "action": '{"name":"WAIT", "arguments":null}',
                "description": "Wait due to parsing error"
            }


class ActionReflector(BaseAgent):
    def init_chat(self) -> list:
        operation_history = []
        system_prompt = "You are a helpful AI assistant for operating mobile phones. Your goal is to verify whether the last action produced any visible changes on the screen. Be lenient in your assessment - any visible change is generally considered a success."
        operation_history.append(["system", [{"type": "text", "text": system_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### User Instruction ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        prompt += "### Progress Status ###\n"
        if info_pool.progress_status != "":
            prompt += f"{info_pool.progress_status}\n\n"
        else:
            prompt += "No progress yet.\n\n"

        prompt += "### Current Subgoal ###\n"
        prompt += f"{info_pool.current_subgoal}\n\n"

        prompt += "---\n"
        prompt += "### Screen Changes Analysis ###\n"
        prompt += "The attached two images are phone screenshots before and after your last action.\n"
        prompt += "Please compare these two images to see if there are ANY visible changes.\n\n"

        prompt += "---\n"
        prompt += "### Latest Action ###\n"
        prompt += f"Action: {info_pool.last_action}\n"
        prompt += f"Expectation: {info_pool.last_summary}\n\n"

        prompt += "---\n"
        prompt += (
            "Compare the two screenshots to determine if the last action produced ANY visible changes. "
            "Be LENIENT in your assessment - almost any visible change should be considered a success, "
            "unless the change clearly indicates an error state.\n\n"

            "LENIENT Evaluation Guidelines:\n"
            "1. If there are ANY visible changes between the screenshots (even minor ones) → SUCCESS\n"
            "2. If the screen shows an obvious error message or clearly wrong page → FAILURE\n"
            "3. Only if there are absolutely NO visible changes → FAILURE\n\n"

            "Examples of changes that should be considered SUCCESS:\n"
            "- Any text changes, even small ones\n"
            "- Any UI element changes (buttons, icons, menus)\n"
            "- Any scrolling or content movement\n"
            "- Any loading indicators or progress bars\n"
            "- Any color changes or visual feedback\n"
            "- Any new elements appearing or existing elements disappearing\n"
            "- Any animation or transition effects\n"
            "- Even subtle changes like cursor position or focus indicators\n\n"

            "Examples of changes that should be considered FAILURE:\n"
            "- Obvious error messages or popups\n"
            "- Crash screens or app freezes\n"
            "- No visible changes at all (identical screenshots)\n\n"

            "IMPORTANT: When in doubt, default to SUCCESS. Only mark as failure if you're absolutely certain "
            "the action failed or produced no changes.\n\n"
        )

        prompt += "Provide your output in the following format containing three parts:\n\n"
        prompt += "### Outcome ###\n"
        prompt += "Choose from the following options. Give your answer as \"A\", \"B\" or \"C\":\n"
        prompt += "A: Successful. There are visible changes between the screenshots.\n"
        prompt += "B: Failed. The screen shows an obvious error state or clearly wrong result.\n"
        prompt += "C: Failed. There are absolutely no visible changes between the screenshots.\n\n"

        prompt += "### Error Description ###\n"
        prompt += "If the action failed (B or C), briefly describe what went wrong. If the action succeeded (A), put \"None\" here.\n\n"

        prompt += "### Progress Status ###\n"
        prompt += "If the action was successful (A), update the progress status based on the observed changes. If the action failed (B or C), copy the previous progress status.\n"

        return prompt

    def parse_response(self, response: str) -> dict:
        outcome = response.split("### Outcome ###")[-1].split("### Error Description ###")[0].replace("\n", " ").replace("  ", " ").strip()
        error_description = response.split("### Error Description ###")[-1].split("### Progress Status ###")[0].replace("\n", " ").replace("  ", " ").strip()
        progress_status = response.split("### Progress Status ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        return {"outcome": outcome, "error_description": error_description, "progress_status": progress_status}


class Notetaker(BaseAgent):
    def init_chat(self) -> list:
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant for operating mobile phones. Your goal is to take notes of important content relevant to the user's request."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### User Instruction ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        prompt += "### Overall Plan ###\n"
        prompt += f"{info_pool.plan}\n\n"

        prompt += "### Current Subgoal ###\n"
        prompt += f"{info_pool.current_subgoal}\n\n"

        prompt += "### Progress Status ###\n"
        prompt += f"{info_pool.progress_status}\n\n"

        prompt += "### Existing Important Notes ###\n"
        if info_pool.important_notes != "":
            prompt += f"{info_pool.important_notes}\n\n"
        else:
            prompt += "No important notes recorded.\n\n"

        prompt += "### Current Screen Information ###\n"
        prompt += (
            f"The attached image is a screenshot showing the current state of the phone. "
            f"Its width and height are {info_pool.width} and {info_pool.height} pixels, respectively.\n"
        )
        prompt += (
            "To help you better perceive the content in this screenshot, we have extracted positional information for the text elements and icons. "
            "The format is: (coordinates; content). The coordinates are [x, y], where x represents the horizontal pixel position (from left to right) "
            "and y represents the vertical pixel position (from top to bottom)."
        )
        prompt += "The extracted information is as follows:\n"

        for clickable_info in info_pool.perception_infos_post:
            if clickable_info['text'] != "" and clickable_info['text'] != "icon: None" and clickable_info['coordinates'] != (0, 0):
                prompt += f"{clickable_info['coordinates']}; {clickable_info['text']}\n"
        prompt += "\n"
        prompt += (
            "Note that this information might not be entirely accurate. "
            "You should combine it with the screenshot to gain a better understanding."
        )
        prompt += "\n\n"

        prompt += "---\n"
        prompt += "Carefully examine the information above to identify any important content that needs to be recorded. IMPORTANT: Do not take notes on low-level actions; only keep track of significant textual or visual information relevant to the user's request.\n\n"

        prompt += "Provide your output in the following format:\n"
        prompt += "### Important Notes ###\n"
        prompt += "The updated important notes, combining the old and new ones. If nothing new to record, copy the existing important notes.\n"

        return prompt

    def parse_response(self, response: str) -> dict:
        important_notes = response.split("### Important Notes ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        return {"important_notes": important_notes}


SHORTCUT_EXMPALE = """
{
    "name": "Tap_Type_and_Enter",
    "arguments": ["x", "y", "text"],
    "description": "Tap an input box at position (x, y), Type the \"text\", and then perform the Enter operation (useful for searching or sending messages).",
    "precondition": "There is a text input box on the screen.",
    "atomic_action_sequence":[
        {"name": "Tap", "arguments_map": {"x":"x", "y":"y"}},
        {"name": "Type", "arguments_map": {"text":"text"}},
        {"name": "Enter", "arguments_map": {}}
    ]
}
"""


class ExperienceReflectorShortCut(BaseAgent):
    def init_chat(self) -> list:
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant specializing in mobile phone operations. Your goal is to reflect on past experiences and provide insights to improve future interactions."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### Current Task ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        prompt += "### Overall Plan ###\n"
        prompt += f"{info_pool.plan}\n\n"

        prompt += "### Progress Status ###\n"
        prompt += f"{info_pool.progress_status}\n\n"

        prompt += "### Atomic Actions ###\n"
        prompt += "Here are the atomic actions in the format of `name(arguments): description` as follows:\n"
        for action, value in ATOMIC_ACTION_SIGNITURES.items():
            prompt += f"{action}({', '.join(value['arguments'])}): {value['description'](info_pool)}\n"
        prompt += "\n"

        prompt += "### Existing Shortcuts from Past Experience ###\n"
        if info_pool.shortcuts != {}:
            prompt += "Here are some existing shortcuts you have created:\n"
            for shortcut, value in info_pool.shortcuts.items():
                prompt += f"- {shortcut}({', '.join(value['arguments'])}): {value['description']} | Precondition: {value['precondition']}\n"
        else:
            prompt += "No shortcuts are provided.\n"
        prompt += "\n"

        prompt += "### Full Action History ###\n"
        if info_pool.action_history != []:
            latest_actions = info_pool.action_history
            latest_summary = info_pool.summary_history
            action_outcomes = info_pool.action_outcomes
            error_descriptions = info_pool.error_descriptions
            progress_status_history = info_pool.progress_status_history
            for act, summ, outcome, err_des, progress in zip(latest_actions, latest_summary, action_outcomes, error_descriptions, progress_status_history):
                if outcome == "A":
                    prompt += f"- Action: {act} | Description: {summ} | Outcome: Successful | Progress: {progress}\n"
                else:
                    prompt += f"- Action: {act} | Description: {summ} | Outcome: Failed | Feedback: {err_des}\n"
            prompt += "\n"
        else:
            prompt += "No actions have been taken yet.\n\n"

        if len(info_pool.future_tasks) > 0:
            prompt += "---\n"
            prompt += "### Future Tasks ###\n"
            prompt += "Here are some tasks that you might be asked to do in the future:\n"
            for task in info_pool.future_tasks:
                prompt += f"- {task}\n"
            prompt += "\n"

        prompt += "---\n"
        prompt += "Carefully reflect on the interaction history of the current task. Check if there are any subgoals that are accomplished by a sequence of successful actions and can be consolidated into new \"Shortcuts\" to improve efficiency for future tasks? These shortcuts are subroutines consisting of a series of atomic actions that can be executed under specific preconditions. For example, tap, type and enter text in a search bar or creating a new note in Notes."

        prompt += "Provide your output in the following format:\n\n"

        prompt += "### New Shortcut ###\n"
        prompt += "If you decide to create a new shortcut (not already in the existing shortcuts), provide your shortcut object in a valid JSON format which is detailed below. If not, put \"None\" here.\n"
        prompt += "A shortcut object contains the following fields: name, arguments, description, precondition, and atomic_action_sequence. The keys in the arguements need to be unique. The atomic_action_sequence is a list of dictionaries, each containing the name of an atomic action and a mapping of its atomic argument names to the shortcut's argument name. If an atomic action in the atomic_action_sequence does not take any arugments, set the `arguments_map` to an empty dict. \n"
        prompt += "IMPORTANT: The shortcut must ONLY include the Atomic Actions listed above. Create a new shortcut only if you are confident it will be useful in the future. Ensure that duplicated shortcuts with overly similar functionality are not included.\n"
        prompt += "PRO TIP: Avoid creating shortcuts with too many arguments, such as involving multiple taps at different positions. All coordinate arguments required for the shortcut should be visible on the current screen. Imagine that when you start executing the shortcut, you are essentially blind.\n"
        prompt += f"Follow the example below to format the shortcut. Avoid adding comments that could cause errors with json.loads().\n {SHORTCUT_EXMPALE}\n\n"
        return prompt

    def add_new_shortcut(self, short_cut_str: str, info_pool: InfoPool) -> str:
        if short_cut_str is None or short_cut_str == "None":
            return
        short_cut_object = extract_json_object(short_cut_str)
        if short_cut_object is None:
            print("Error! Invalid JSON for adding new shortcut: ", short_cut_str)
            return
        short_cut_name = short_cut_object["name"]
        if short_cut_name in info_pool.shortcuts:
            print("Error! The shortcut already exists: ", short_cut_name)
            return
        info_pool.shortcuts[short_cut_name] = short_cut_object
        print("Updated short_cuts:", info_pool.shortcuts)

    def parse_response(self, response: str) -> dict:
        new_shortcut = response.split("### New Shortcut ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        return {"new_shortcut": new_shortcut}


class ExperienceReflectorTips(BaseAgent):
    def init_chat(self) -> list:
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant specializing in mobile phone operations. Your goal is to reflect on past experiences and provide insights to improve future interactions."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, info_pool: InfoPool) -> str:
        prompt = "### Current Task ###\n"
        prompt += f"{info_pool.instruction}\n\n"

        prompt += "### Overall Plan ###\n"
        prompt += f"{info_pool.plan}\n\n"

        prompt += "### Progress Status ###\n"
        prompt += f"{info_pool.progress_status}\n\n"
    
        prompt += "### Existing Tips from Past Experience ###\n"
        if info_pool.tips != "":
            prompt += f"{info_pool.tips}\n\n"
        else:
            prompt += "No tips recorded.\n\n"

        prompt += "### Full Action History ###\n"
        if info_pool.action_history != []:
            latest_actions = info_pool.action_history
            latest_summary = info_pool.summary_history
            action_outcomes = info_pool.action_outcomes
            error_descriptions = info_pool.error_descriptions
            progress_status_history = info_pool.progress_status_history
            for act, summ, outcome, err_des, progress in zip(latest_actions, latest_summary, action_outcomes, error_descriptions, progress_status_history):
                if outcome == "A":
                    prompt += f"- Action: {act} | Description: {summ} | Outcome: Successful | Progress: {progress}\n"
                else:
                    prompt += f"- Action: {act} | Description: {summ} | Outcome: Failed | Feedback: {err_des}\n"
            prompt += "\n"
        else:
            prompt += "No actions have been taken yet.\n\n"
            
        if len(info_pool.future_tasks) > 0:
            prompt += "---\n"
            # if the setting provides future tasks explicitly
            prompt += "### Future Tasks ###\n"
            prompt += "Here are some tasks that you might be asked to do in the future:\n"
            for task in info_pool.future_tasks:
                prompt += f"- {task}\n"
            prompt += "\n"

        prompt += "---\n"
        prompt += "Carefully reflect on the interaction history of the current task. Check if there are any general tips that might be useful for handling future tasks, such as advice on preventing certain common errors?\n\n"

        prompt += "Provide your output in the following format:\n\n"

        prompt += "### Updated Tips ###\n"
        prompt += "If you have any important new tips to add (not already included in the existing tips), combine them with the current list. If there are no new tips, simply copy the existing tips here. Keep your tips concise and general.\n"
        return prompt

    def parse_response(self, response: str) -> dict:
        updated_tips = response.split("### Updated Tips ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        return {"updated_tips": updated_tips}


class ExperienceRetrieverShortCut(BaseAgent):
    def init_chat(self) -> list:
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant specializing in mobile phone operations. Your goal is to select relevant shortcuts from previous experience to the current task."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, instruction, shortcuts) -> str:
        
        prompt = "### Existing Shortcuts from Past Experience ###\n"
        for shortcut, value in shortcuts.items():
            prompt += f"- Name: {shortcut} | Description: {value['description']}\n"
        
        prompt += "\n"
        prompt += "### Current Task ###\n"
        prompt += f"{instruction}\n\n"

        prompt += "---\n"
        prompt += "Carefully examine the information provided above to pick the shortcuts that can be helpful to the current task. Remove shortcuts that are irrelevant to the current task.\n"

        prompt += "Provide your output in the following format:\n\n"
        prompt += "### Selected Shortcuts ###\n"
        prompt += "Provide your answer as a list of selected shortcut names: [\"shortcut1\", \"shortcut2\", ...]. If there are no relevant shortcuts, put \"None\" here.\n"
        return prompt
    
    def parse_response(self, response: str) -> dict:
        selected_shortcuts_str = response.split("### Selected Shortcuts ###")[-1].replace("\n", " ").replace("  ", " ").strip()
        try:
            selected_shortcut_names = extract_json_object(selected_shortcuts_str, json_type="list")
            selected_shortcut_names = [s.strip() for s in selected_shortcut_names]
        except:
            selected_shortcut_names = []
            
        return {"selected_shortcut_names": selected_shortcut_names}


class ExperienceRetrieverTips(BaseAgent):
    def init_chat(self) -> list:
        operation_history = []
        sysetm_prompt = "You are a helpful AI assistant specializing in mobile phone operations. Your goal is to select relevant tips from previous experience to the current task."
        operation_history.append(["system", [{"type": "text", "text": sysetm_prompt}]])
        return operation_history

    def get_prompt(self, instruction, tips) -> str:
        prompt = "### Existing Tips from Past Experience ###\n"
        prompt += f"{tips}\n\n"
        
        prompt += "\n"
        prompt += "### Current Task ###\n"
        prompt += f"{instruction}\n\n"

        prompt += "---\n"
        prompt += "Carefully examine the information provided above to pick the tips that can be helpful to the current task. Remove tips that are irrelevant to the current task.\n"

        prompt += "Provide your output in the following format:\n\n"
        prompt += "### Selected Tips ###\n"
        prompt += "Tips that are generally useful and relevant to the current task. Feel free to reorganize the bullets. If there are no relevant tips, put \"None\" here.\n"

        return prompt
    
    def parse_response(self, response: str) -> dict:
        selected_tips = response.split("### Selected Tips ###")[-1].replace("\n", " ").replace("  ", " ").strip()        
        return {"selected_tips": selected_tips}