# Agent-STAR ReAct 框架实现解读：从 Prompt 到工具调用

> 仓库：`WxxShirley/Agent-STAR`  
> 分支：`reading-notes`，基线提交 `14aa665 feat: RL codes init`  
> 范围：`Inference/`（推理/评测）与 `RL/rllm/`（训练）两套 ReAct 实现  
> 目标：把「system prompt 怎么约定格式 → 模型怎么输出 → harness 怎么解析 → 工具怎么执行 → 结果怎么回填 → 循环怎么结束」这条链路讲清楚。

---

## 0. 一句话总结

Agent-STAR 的 ReAct 不是框架黑魔法，而是一个**文本协议 + 字符串解析 + 工具调用 + 消息回填**的循环：

```text
System Prompt（定义 <think>/<tool_call>/<answer> 格式和工具 schema）
        ↓
LLM 生成一段文本：<think>...</think><tool_call>{"name":..., "arguments":{...}}</tool_call>
        ↓
Harness 用字符串/正则解析出 name + arguments
        ↓
Harness 调 Python 工具（pandas 查本地 CSV）
        ↓
工具返回字符串，Harness 包成 <tool_response>...</tool_response> 作为 user 消息追加
        ↓
再次请求 LLM，直到它输出 <answer>...</answer>（或触达 token/turn 上限）
```

LLM **不会真的执行函数**；它只负责生成“我要调用某个工具”的文本，执行全部由 harness 完成。

---

## 0.1 核心观念：一次调用 = 一个决策步，不是一次吐一大段

普通 chat 是「一次模型调用 → 生成一整段完整回答」；ReAct 是「一次模型调用 → 只生成一个决策步（一段 `<think>` + 一个 `<tool_call>` 或 `<answer>`）→ harness 执行工具 → 再调用下一次」。

- **不是模型在一次生成里连续调工具**：模型只输出文本；解析、执行工具、把 `<tool_response>` 拼回 `messages`、再次请求模型，都是 harness 的外层 `while` 循环。
- **“一小段”不是固定长度**：`<think>` 可以很长（本仓库单次 `max_tokens=8192`），但语义上只是一个 turn——一个思考 + 一个工具调用/答案。
- **为什么会停**：prompt 规定每轮只能有一个 `<think>` 和一个 `<tool_call>`；模型在训练后学会在 `</tool_call>` 后停；`max_tokens` 兜底。
- **多次调用靠 `messages` 串起来**：每轮把 assistant 输出和 `<tool_response>` 追加进 `messages`，下一轮模型看到的是完整历史。
- **`max_turns=60` 是模型调用次数**，不是 token 数。

一句话：**ReAct 的长轨迹不是一次生成的，而是很多次「短决策」由 harness 串起来的。**

---

## 1. 两套实现：推理版与训练版

| | 推理/评测版 | 训练版 |
|---|---|---|
| 入口 | `Inference/main.py` → `TravelReActAgent` | `RL/rllm/agents/travel_agent.py` → `TravelAgentFormat` |
| System prompt | `Inference/prompt.py` 的 `TRAVEL_SYSTEM_PROMPT` | `RL/rllm/agents/system_prompts.py` 的 `TRAVEL_SYSTEM_PROMPT`（内容基本一致） |
| 工具注册 | `Inference/react_agent.py` 的 `TOOL_MAP` | `MultiTool(tools=...)` / `MultiTool(tool_map=...)` |
| 工具解析 | `split("<tool_call>")` + `json.loads` | `ToolParser.parse()`（Qwen/R1 两种格式） |
| 格式校验 | 只检查标签是否存在 | `format_check()` 严格校验标签数量/顺序/JSON |
| 结束方式 | 模型输出 `<answer>`；或 token/turn 上限 | 模型输出 `<answer>` → 包装成 `finish` 工具 → 环境打分 |
| 工具执行 | `self.tools[name].call(args)` | `TravelToolEnvironment._execute_tool_calls()` → `MultiTool` |
| 结果回填 | `{"role": "user", "content": "<tool_response>..."}` | 同样回填为 `<tool_response>` user 消息 |
| 用途 | 跑 validation/test、生成预测 | RL rollout、算 reward、训练 |

两套代码**结构相似但不是同一份**：改提示词/格式时，推理和训练要分别改；训练版还多了严格 `format_check`、`finish` 伪工具和环境 reward。

---

## 2. 第一层：Prompt 定义 ReAct 协议

文件：[`Inference/prompt.py`](../Inference/prompt.py)

### 2.1 只允许两种回复格式

`TRAVEL_SYSTEM_PROMPT` 开头就把协议写死（`prompt.py:3-10`）：

```text
Critical Format Requirements:
- Each response must follow EXACTLY one of these two patterns:
  1. <think>thinking process</think><tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>
  2. <think>thinking process</think><answer>final travel plan</answer>
- You can have ONLY ONE <think> and ONE <tool_call> per response
- NEVER combine multiple tool calls in a single response
- After gathering all information, provide the final answer using pattern 2.
- The final itinerary must be wrapped in CLOSED <answer> ... </answer> tags.
```

这四行决定了整个 harness 的解析逻辑：

- 每轮最多一个 `<think>`；
- 每轮要么一个 `<tool_call>`，要么一个 `<answer>`；
- 不允许一轮里连续调多个工具；
- 最终答案必须用闭合的 `<answer>...</answer>` 包起来。

### 2.2 工具 schema 直接写在 prompt 里

同一文件 `prompt.py:12-114` 用 `<tools>...</tools>` 包了 6 个工具的 JSON Schema，例如 `SearchFlight`（`prompt.py:15-34`）：

```json
{
    "name": "SearchFlight",
    "description": "Search for flight information between cities on specific dates.",
    "parameters": {
        "type": "object",
        "properties": {
            "departure": {"type": "string", "description": "The departure city name."},
            "destination": {"type": "string", "description": "The destination city name."},
            "date": {"type": "string", "description": "Travel date in YYYY-MM-DD format."}
        },
        "required": ["departure", "destination", "date"]
    }
}
```

六个工具分别是：`SearchFlight`、`GoogleDistanceMatrix`、`SearchAccommodation`、`SearchRestaurant`、`SearchAttraction`、`SearchCity`。

### 2.3 任务约束与示例

`prompt.py:116-132` 补充了行为约束：

- 只调用一个工具、不要串联多个；
- 绝对信任工具输出，不要编造“酒店早餐”等工具没返回的信息；
- 信息收集完后，按天输出完整行程；
- 最后给了一个 `<think>` + `<tool_call>` 的示例。

**关键点**：模型看到的不是 Python 函数，而是这段文本协议。它“会调工具”，是因为 prompt 告诉它“想调工具就输出这个格式”，以及训练/后训练让它学会了这个格式。

---

## 3. 推理侧：ReAct 循环怎么跑

文件：[`Inference/react_agent.py`](../Inference/react_agent.py)

### 3.1 初始化：工具注册表

`react_agent.py:10-17` 用一个字典把工具名映射到工具对象：

```python
TOOL_MAP = {
    "SearchFlight": SearchFlight(),
    "SearchAccommodation": SearchAccommodation(),
    "SearchRestaurant": SearchRestaurant(),
    "SearchAttraction": SearchAttraction(),
    "SearchCity": SearchCity(),
    "GoogleDistanceMatrix": GoogleDistanceMatrix(),
}
```

`TravelReActAgent.__init__`（`react_agent.py:28-48`）保存 `system_prompt`、`TOOL_MAP`、`max_turns`、`max_context`、tokenizer。实际入口 `Inference/main.py:29-30` 的默认值是：

```python
parser.add_argument("--max_turns", type=int, default=60)
parser.add_argument("--max_context", type=int, default=64*1024)
```

注意：`TravelReActAgent` 自己的 `max_turns` 默认是 50（`react_agent.py:33`），但通过 `main.py` 跑时会被 CLI 的 60 覆盖。直接实例化类时用的是 50。

### 3.2 主循环：`run()`

核心在 `react_agent.py:88-168`。去掉日志和格式化后，结构是：

```python
messages = [
    {"role": "system", "content": self.system_prompt},
    {"role": "user", "content": query},
]

num_llms_available = self.max_turns
while num_llms_available:
    num_llms_available -= 1

    llm_response = self.call_server(messages)
    messages.append({"role": "assistant", "content": llm_response})

    if "<tool_call>" in llm_response and "</tool_call>" in llm_response:
        # 解析 + 执行 + 回填
        ...
    elif "<answer>" in llm_response and "</answer>" in llm_response:
        prediction = extract_answer(llm_response)
        break

    if self.count_tokens(messages) > self.max_context:
        # 让模型总结成答案
        ...
        break
```

这段循环就是 ReAct 的骨架：

1. 把 system prompt 和用户问题放进 `messages`；
2. 调 LLM，拿到一段文本；
3. 把模型输出原样追加为 `assistant` 消息；
4. 如果文本里有 `<tool_call>`，解析并执行工具，把结果追加为 `user` 消息；
5. 如果文本里有 `<answer>`，提取答案并结束；
6. 否则继续下一轮，直到轮数或 token 上限。

### 3.3 解析 `<tool_call>`：字符串切分 + JSON

`react_agent.py:106-111`：

```python
if ("<tool_call>" in llm_response and "</tool_call>" in llm_response):
    try:
        tool_call = llm_response.split("<tool_call>")[1].split("</tool_call>")[0].strip()
        tool_call = json.loads(tool_call)
        tool_name = tool_call["name"]
        tool_params = tool_call["arguments"]
```

这里没有用 OpenAI 的 `tools=` / `tool_calls` 字段，而是直接从模型文本里截出 `<tool_call>` 中间的内容，再 `json.loads`。所以：

- 模型必须输出合法 JSON；
- 标签必须闭合；
- 一轮只解析第一个 `<tool_call>`（prompt 也要求一轮只能一个）。

### 3.4 执行工具并回填 `<tool_response>`

`react_agent.py:112-119`：

```python
if tool_name in self.tools:
    tool_response = self.tools[tool_name].call(tool_params)
    tool_response = f"<tool_response>\n{tool_response}</tool_response>"
else:
    tool_response = f"<tool_response>\nTool {tool_name} not found, please rethink your tool call and try again.</tool_response>"

messages.append({"role": "user", "content": tool_response})
```

三个细节：

1. **工具名必须在 `TOOL_MAP` 里**，否则返回一条“工具不存在”的观察，循环继续；
2. **工具返回值是字符串**，直接包进 `<tool_response>`；
3. **回填角色是 `user`，不是 `tool`**。这是这套自定义协议的特点；OpenAI 原生 function calling 才会用 `role: "tool"` + `tool_call_id`。

如果工具执行抛异常（`react_agent.py:120-123`）：

```python
except Exception as e:
    tool_response = f"<tool_response>\nError calling tool: {e}</tool_response>"
    messages.append({"role": "user", "content": tool_response})
```

错误也不会终止循环，而是作为观察返回给模型，让它自己改参数/换工具/重试。

### 3.5 结束条件

`react_agent.py:125-153` 有四条路径：

| 终止原因 | 触发条件 | 结果 |
|---|---|---|
| `answer` | 出现完整的 `<answer>...</answer>` | `extract_answer` 取出答案，正常结束 |
| `answer`（容错） | 只有 `<answer>` 没有 `</answer>`（注释说是 GPT-OSS-120B 的 bug） | 自动补 `</answer>`，取 `<answer>` 后的文本 |
| `token limits` | `count_tokens(messages) > max_context` | 把最后一条消息换成“请总结生成行程”，再调一次模型，结束 |
| `turn limits` | 用满 `max_turns` 仍没有答案 | `prediction = "answer not found"` |

`extract_answer` 在 `react_agent.py:20-25`：

```python
def extract_answer(response: str) -> str:
    if "<answer>" in response and "</answer>" in response:
        lpos = response.find("<answer>")
        rpos = response.rfind("</answer>")
        return response[lpos+len("<answer>"):rpos].strip()
    return ""
```

---

## 4. 工具内部：一次 `SearchFlight` 到底做了什么

文件：[`Inference/tools/tool_flight.py`](../Inference/tools/tool_flight.py)

`SearchFlight.__init__`（`tool_flight.py:5-8`）在启动时把 CSV 读进 pandas：

```python
self.data = pd.read_csv(self.path).dropna()[[
    'Flight Number', 'Price', 'DepTime', 'ArrTime',
    'ActualElapsedTime', 'FlightDate', 'OriginCityName',
    'DestCityName', 'Distance'
]]
```

`call()`（`tool_flight.py:10-36`）做三件事：

```python
# 1. 参数校验
if "departure" not in parameters or ...:
    return "Invalid parameters. Please provide departure, destination and date."

# 2. 三列过滤
filtered_data = self.data[self.data["OriginCityName"] == departure]
filtered_data = filtered_data[filtered_data["DestCityName"] == destination]
filtered_data = filtered_data[filtered_data["FlightDate"] == date]

# 3. 格式化返回
if len(filtered_data) == 0:
    return f"There is no available flight from {departure} to {destination} on {date}. Please rethink your flight search and try again."

return f"A SearchFlight for ... found the following {len(filtered_data)} flights:\n" + ...
```

它返回的是**自然语言字符串**，不是结构化对象。这是 ReAct 的关键：工具输出直接拼回上下文，模型像读文档一样读它。

其他工具（`SearchRestaurant`、`SearchAttraction`、`SearchAccommodation`、`SearchCity`、`GoogleDistanceMatrix`）在 `Inference/tools/` 下，结构相同：参数校验 → pandas/距离计算 → 返回字符串。

---

## 4.1 答案之后：`a_T` 怎么变成可评测的 JSON

ReAct 循环产出的是自然语言行程（`<answer>` 里的 `a_T`），评测还需要把它转成逐日 JSON。

- `Inference/main.py:96` 调用的是 `agent.run(task["query"])`，没有传 `format_result=True`，所以写进 `predictions.jsonl` 的 `plan` 是**自然语言文本**，`format_plan` 是 `None`。
- 格式化在 `Inference/post_process.py`：validation 走 `format_planning`，test 走 `format_planning_for_official_test`（`post_process.py:33-36`）。
- 两者都在 `Inference/utils.py:46-53` 里，把 `FORMAT_PLANNING` 模板（`Inference/prompt.py:136-189`）里的 `{{{user_query}}}` / `{{{planning_text}}}` 替换掉，再调一次 LLM 输出严格 JSON。
- 最后 `Inference/eval.py` 用这份 JSON 去查常识约束/硬约束，算 micro/macro/success。

所以完整链路是：

```text
ReAct 循环 → <answer> 自然语言行程（a_T）
    → post_process.py：LLM 格式化
    → JSON 行程
    → eval.py：规则打分
```

---

## 5. 一次完整调用的消息流转

以 “Dallas → Peoria，2022-03-16” 为例：

```text
[system]  TRAVEL_SYSTEM_PROMPT（两种格式 + 6 个工具 schema + 任务约束）
[user]    Please create a travel plan ... Dallas ... Peoria ... 2022-03-16 ...

[assistant]
<think>先查 Dallas 到 Peoria 的航班</think>
<tool_call>
{"name": "SearchFlight", "arguments": {"departure": "Dallas", "destination": "Peoria", "date": "2022-03-16"}}
</tool_call>

[harness] 解析出 name=SearchFlight, arguments={...}
[harness] 调 SearchFlight.call({...})
[tool]    返回：
          A SearchFlight for Dallas to Peoria on 2022-03-16 found the following N flights:
          1. [航班号] $价格. Departure: ..., Arrival: ..., ...
          ...

[harness] 追加：
[user]    <tool_response>
          A SearchFlight for Dallas to Peoria ... found the following N flights:
          ...
          </tool_response>

[assistant]
<think>航班有了，接着查住宿</think>
<tool_call>
{"name": "SearchAccommodation", "arguments": {"city": "Peoria"}}
</tool_call>

... 继续查餐厅、景点、距离 ...

[assistant]
<think>信息齐了，开始写行程</think>
<answer>
Day 1: ...
Day 2: ...
</answer>

[harness] extract_answer → 行程文本 → 交给格式化/评测
```

用一张简图表示：

```text
User Query
   │
   ▼
System Prompt + Query ──► LLM
   │                      │
   │        <think> + <tool_call>{name,args}
   │                      ▼
   │                 Harness 解析 JSON
   │                      │
   │                      ▼
   │                 Python Tool.call(args)
   │                      │
   │                      ▼
   │                 返回字符串
   │                      │
   │        <tool_response>...</tool_response>（role=user）
   │                      │
   └──────────────────────┘
              循环，直到 <answer> 或上限
```

---

## 6. 训练侧：ReAct 循环的另一套实现

推理版用于评测；训练版在 `RL/rllm/`，多了格式校验、`finish` 伪工具、环境 reward 和轨迹记录。

### 6.1 `TravelAgentFormat`：Agent 侧

文件：[`RL/rllm/agents/travel_agent.py`](../RL/rllm/agents/travel_agent.py)

初始化（`travel_agent.py:19-47`）：

- `system_prompt` 来自 `rllm.agents.system_prompts.TRAVEL_SYSTEM_PROMPT`；
- `MultiTool` 负责工具集合；
- `ToolParser` 负责把模型文本解析成 `ToolCall`；
- `self.tools_prompt = self.tool_parser.get_tool_prompt(...)` 生成工具说明（但 `reset()` 里实际只用 `self.system_prompt`，因为 prompt 本身已经包含工具 schema）。

`update_from_env`（`travel_agent.py:175-178`）把环境观察转成消息：

```python
obs_messages = self._format_observation_as_messages(observation)
self.messages.extend(obs_messages)
```

`_format_observation_as_messages`（`travel_agent.py:54-72`）对 `tool_outputs` 的处理：

```python
for tool_call_id, tool_output_str in obs["tool_outputs"].items():
    messages.append({
        "role": "user",
        "content": "<tool_response>\n" + tool_output_str + "</tool_response>",
    })
```

和推理版一样：**工具结果作为 user 消息回填**。

### 6.2 严格格式校验：`format_check`

`travel_agent.py:74-173` 的 `format_check` 比推理版严格得多：

- 必须恰好一个 `<think>` / `</think>`；
- 必须以 `<think>` 开头；
- `<think>` 之后只能出现 `<answer>` 或 `<tool_call>`，不能两者混用；
- 不允许嵌套标签；
- 每个 `<tool_call>` 里的内容必须是合法 JSON。

如果格式错误，`update_from_model` 会把 `termination` 设为错误原因，并在没有工具调用时包装成 `finish` 伪工具（`travel_agent.py:218-230`）：

```python
tool_calls_dict = [{
    "id": str(uuid.uuid4()),
    "type": "function",
    "function": {
        "name": "finish",
        "arguments": {
            "response": assistant_content,
            "termination": termination,
        },
    },
}]
```

也就是说：**训练时“给出答案”本身也被建模成一次工具调用**，工具名是 `finish`；环境看到 `finish` 就不再执行普通工具，而是拿 `response` 去算 reward。

### 6.3 环境侧：`TravelToolEnvironment`

文件：[`RL/rllm/environments/tools/travel_tool_env.py`](../RL/rllm/environments/tools/travel_tool_env.py)

`step()`（`travel_tool_env.py:47-93`）的逻辑：

```python
done = self.step_count >= self.max_steps or isinstance(action, str)

if isinstance(action, list) and action:
    for tool_call in action:
        if tool_call.get("function", {}).get("name") == "finish":
            done = True
            break

if done:
    # 取 finish 的 response，调 reward_fn 打分
    return {}, reward, done, {...}

tool_calls = action
tool_outputs = self._execute_tool_calls(tool_calls)
return {"tool_outputs": tool_outputs}, reward, done, {...}
```

`_execute_tool_calls()`（`travel_tool_env.py:95-119`）逐个执行工具：

```python
tool_name = tool_call["function"]["name"]
tool_call_id = tool_call["id"]
tool_args = json.loads(tool_call["function"]["arguments"])
tool_output = self.tools(tool_name=tool_name, **tool_args)
tool_output_str = tool_output.to_string()
tool_outputs[tool_call_id] = tool_output_str

if not self.validation and TOOL_CALL_ERROR and random.random() < TOOL_CALL_ERROR_PERCENTAGE:
    tool_outputs[tool_call_id] = f"Error: Current tool {tool_name} ... is not available."
```

这里就是论文“环境稳定性”实验的注入点：`TOOL_CALL_ERROR` / `TOOL_CALL_ERROR_PERCENTAGE`。注入的也是字符串错误，回填给模型，模型可以重试。

### 6.4 轨迹：`Step` / `Trajectory`

文件：[`RL/rllm/agents/agent.py`](../RL/rllm/agents/agent.py)

`TravelAgentFormat.update_from_model` 最后会构造一个 `Step`（`travel_agent.py:234-240`）：

```python
new_step = Step(
    chat_completions=copy.deepcopy(self.chat_completions),
    action=tool_calls_dict,
    model_response=response,
    observation=self.current_observation,
)
self._trajectory.steps.append(new_step)
```

`Step` 的字段（`agent.py:8-21`）包括：

- `chat_completions`：这一步之前的完整消息；
- `observation`：环境返回；
- `action`：解析出的工具调用；
- `model_response`：模型原始文本；
- `reward` / `done` / `mc_return`：由引擎/环境填写。

RL 训练时，rollout 生成的 `Trajectory` 就是这些 `Step` 的序列；训练后端再用它计算 logprob/advantage/loss。

---

## 7. 推理版 vs 训练版：关键差异

| 维度 | 推理版 `TravelReActAgent` | 训练版 `TravelAgentFormat` |
|---|---|---|
| 解析方式 | `split` + `json.loads` | `ToolParser.parse()`（Qwen/R1） |
| 格式校验 | 只检查标签存在 | `format_check` 严格校验 |
| 多工具 | prompt 要求一轮一个 | `format_check` 允许多个 `<tool_call>`，但 JSON 必须合法 |
| 结束 | `<answer>` 或上限 | `<answer>` → `finish` 工具 → 环境 reward |
| 工具执行 | `TOOL_MAP[name].call(args)` | `MultiTool(tool_name=..., **args)` |
| 轨迹 | 只返回 `messages`/`plan` | `Trajectory` + `Step`，供 RL 训练 |
| 错误 | 追加 `<tool_response>Error...` | 同样追加；环境还可注入错误 |
| 用途 | 评测/预测 | rollout/训练 |

**一句话**：推理版是“能跑通 ReAct 的最小实现”；训练版是“可被 RL 采样、可打分、可回放”的 ReAct。

---

## 8. 容易踩的坑

1. **`max_turns` 有两个默认值**：`TravelReActAgent` 类默认 50，`Inference/main.py` CLI 默认 60。通过 `main.py` 跑时是 60。
2. **推理版没有用原生 function calling**：`call_server()` 没有传 `tools=`；不要在这里找 `response.choices[0].message.tool_calls`。训练侧 `RL/rllm/agents/swe_agent.py:21` 才有原生 `tool_calls` 的用法。
3. **工具结果的角色是 `user`**：不是 `tool`。所以消息里不会出现 `tool_call_id`；这是自定义协议。
4. **工具名/参数错误不会中断循环**：错误会作为 `<tool_response>` 回填，模型自己决定重试/换工具/放弃。
5. **训练版提示词是另一份**：`RL/rllm/agents/system_prompts.py`，不是 `Inference/prompt.py`。改格式要两边都改，否则训练/推理不一致。
6. **`tools_prompt` 生成了但没拼进 system prompt**：`TravelAgentFormat.reset()` 只放 `self.system_prompt`；因为 prompt 本身已经包含工具 schema，不要误以为 `tools_prompt` 没生效。
7. **D6 的 token mask 不在 agent 层**：`travel_agent.py` 只负责拼 `chat_completions`；`tool_response` 是否参与 loss 由训练后端（`RL/verl` / rLLM）的 mask 逻辑决定，读代码时要继续往训练侧看。
8. **`SearchFlight` 的 CSV 路径是相对路径**：`../database/clean_Flights_2022.csv`，从 `Inference/` 下运行才找得到；否则要改 `path`。

---

## 9. 建议阅读路线

1. `Inference/prompt.py:1-133`：先看格式约定和 6 个工具 schema。
2. `Inference/react_agent.py:10-17`：工具注册表。
3. `Inference/react_agent.py:88-168`：主循环；重点看 `106-123`（解析/执行/回填）和 `125-153`（终止）。
4. `Inference/tools/tool_flight.py:4-36`：一个工具的具体实现。
5. `Inference/main.py:29-30, 67-73`：CLI 参数和 Agent 构造。
6. `RL/rllm/agents/travel_agent.py:54-72, 74-173, 180-242`：训练版的观察回填、格式校验、`finish` 工具。
7. `RL/rllm/environments/tools/travel_tool_env.py:47-119`：环境 `step`、工具执行、错误注入。
8. `RL/rllm/agents/agent.py:8-21`：`Step` 字段，理解轨迹是怎么被记录下来的。
9. `RL/rllm/parser/tool_parser.py:187-253`：Qwen 格式的 `ToolParser`，对照推理版的 `split` + `json.loads`。

---

## 10. 结论

Agent-STAR 的 ReAct 可以概括为：

> **Prompt 定义“怎么说”，模型负责“说”，harness 负责“听懂并执行”，环境负责“返回结果/打分”，循环直到模型说 `<answer>`。**

推理版和训练版共享同一套文本协议（`<think>` / `<tool_call>` / `<answer>` / `<tool_response>`），但训练版多了严格格式校验、`finish` 伪工具、`Trajectory/Step` 记录和 reward 计算。理解这条链路后，再看 `RL/` 里的 GRPO 训练，就能把“模型输出文本 → 工具调用 → 环境反馈 → 轨迹 → advantage”串起来。
