# verl 框架与 RL 常用组件说明（结合 Agent-STAR 代码）

> 仓库：`WxxShirley/Agent-STAR`  
> 分支：`reading-notes`  
> 代码范围：`RL/verl/`、`RL/rllm/`、`RL/examples/travel/`  
> 目标：先建立对 `verl` 的整体认识，再把 `FSDP`、`FSDP2`、`Megatron` 这些并行训练后端和实际代码对应起来。  
> 如果你是第一次接触 Ray / verl / Worker 这些概念，可以先跳到文末第 8 节“初学者补充”。

---

## 0. 一句话总结

`verl` 是一个面向 LLM 的分布式 RL 训练框架：

- **训练侧**：支持 FSDP、FSDP2、Megatron-LM；
- **生成侧**：支持 vLLM、SGLang、HF Transformers；
- **算法侧**：支持 PPO、GRPO、DAPO、RLOO、REINFORCE++ 等；
- **调度侧**：用 Ray 管理多机多卡 worker，用 `WorkerGroup` 统一调用多个 GPU worker。

Agent-STAR 的 RL 训练是在 `verl` 之上加了一层 `rllm`：

```text
Agent-STAR 训练入口
  └─ rllm（AgentTrainer / TaskRunner / AgentPPOTrainer / AgentExecutionEngine）
      └─ verl（RayPPOTrainer / WorkerGroup / FSDP 或 Megatron Worker / Rollout 接入）
          └─ PyTorch / Ray / vLLM / Megatron-LM
```

在本地仓库里：

- `RL/verl/` 是 `volcengine/verl` 的 submodule，版本号 `0.5.0`；
- `RL/verl/verl/` 是 `verl` 的 Python 包源码；
- `RL/rllm/` 是 Agent-STAR 的 Agent/Environment RL 封装；
- `RL/pyproject.toml` 声明的包名是 `rllm`；
- `RL/verl/pyproject.toml` 声明的包名是 `verl`。

---

## 1. verl 是什么

### 1.1 定位

`verl` 是字节跳动 Seed 团队发起、社区维护的 LLM 强化学习框架，也是论文 **HybridFlow: A Flexible and Efficient RLHF Framework** 的开源实现。

它最核心的想法是：**把“RL 算法流程”和“底层模型并行/推理引擎”解耦**。

你可以把它理解成两层：

| 层 | 负责什么 | 典型组件 |
|---|---|---|
| 控制层（Controller） | 决定 RL 数据流：采样、reward、advantage、更新 | `RayPPOTrainer`、`DataProto`、`compute_advantage`、`compute_policy_loss` |
| 执行层（Worker） | 真正在 GPU 上加载模型、forward/backward、生成 | `FSDP` / `FSDP2` / `Megatron` worker、vLLM/SGLang rollout |

控制层不关心模型具体怎么切分到 8 张卡；执行层只暴露 `update_actor`、`compute_log_prob`、`generate_sequences` 这类远程方法。

### 1.2 verl 的主要能力

从 `RL/verl/README.md` 可以看到它支持：

- 训练后端：**FSDP**、**FSDP2**、**Megatron-LM**；
- rollout 后端：**vLLM**、**SGLang**、**HF Transformers**；
- 算法：PPO、GRPO、DAPO、RLOO、REINFORCE++、ReMax 等；
- 模型：HuggingFace Transformers 兼容模型，包括 Qwen、Llama、DeepSeek、MoE 等；
- 其他：LoRA、sequence parallelism、dynamic batch size、checkpoint、实验跟踪等。

### 1.3 在 Agent-STAR 里，verl 负责什么

Agent-STAR 不是从零重写 RL 框架，而是：

- 用 `verl` 作为底层的分布式训练/rollout 基础设施；
- 在 `rllm` 里实现 Agent 与 Environment 的多轮交互，例如：
  - `TravelAgentFormat`：解析 `<think>` / `<tool_call>` / `<answer>`；
  - `TravelToolEnvironment`：执行 Travel 工具、计算 MACRO/SUM reward；
  - `AsyncAgentExecutionEngine`：异步跑多条 ReAct 轨迹；
  - `AgentPPOTrainer`：继承 `verl` 的 `RayPPOTrainer`，把 agent rollout 接入 GRPO 训练循环。

所以读 Agent-STAR 的 RL 代码时，看到两类 import 是正常的：

```python
from rllm.trainer.agent_trainer import AgentTrainer
from rllm.trainer.verl.train_agent_ppo import TaskRunner
from rllm.trainer.verl.agent_ppo_trainer import AgentPPOTrainer

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, ResourcePoolManager, Role
from verl.workers.fsdp_workers import ActorRolloutRefWorker
```

---

## 2. RL 常用组件：概念 + 代码对应

### 2.1 Agent / Environment / Rollout / Trajectory

| 概念 | 在 Agent-STAR 中的含义 | 代码位置 |
|---|---|---|
| Agent | 负责解析模型输出、维护消息历史、决定下一步是调用工具还是回答 | `RL/rllm/agents/travel_agent.py` |
| Environment | 执行工具、维护任务状态、在终局调用 reward_fn | `RL/rllm/environments/tools/travel_tool_env.py` |
| Rollout | 当前策略与环境交互，生成轨迹 | `RL/rllm/engine/agent_execution_engine.py` |
| Trajectory | 一条完整交互记录：多轮 assistant 消息、tool response、最终 reward | `agent_execution_engine.py:run_agent_trajectory_async()` |
| Response / 轨迹 | 在 GRPO 里通常把一条完整 trajectory 当成一个“回答” | `AgentPPOTrainer._transform_agent_trajectories()` |

在普通单轮 RL 里，一个 prompt 对应一个 response；在 Travel Agent 里，一个 prompt 可能对应多轮模型调用：

```text
system + user query
  → assistant: <think>..</think><tool_call>...</tool_call>
  → tool_response
  → assistant: <think>..</think><tool_call>...</tool_call>
  → tool_response
  → assistant: <think>..</think><answer>...</answer>
  → terminal reward
```

整条轨迹最后只得到一个标量 reward（如 MACRO 的 0–3 分）。

### 2.2 Actor / Critic / RefPolicy / RewardModel / Rollout

`verl` 用 `Role` 枚举表示训练中的逻辑角色（`ray_trainer.py:67-78`）：

```python
class Role(Enum):
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
```

各自含义：

| 角色 | 作用 | 什么时候需要 |
|---|---|---|
| `Actor` | 策略模型，被优化器更新 | 始终需要 |
| `Rollout` | 用当前策略采样生成 | 始终需要 |
| `ActorRollout` | 训练和采样共用同一个模型的 hybrid engine | Agent-STAR 默认使用 |
| `Critic` | 价值网络，估计 value / 计算 GAE | PPO 需要；GRPO 不需要 |
| `RefPolicy` | 参考策略，计算 KL 约束 | 使用 KL loss 或 KL reward 时需要 |
| `RewardModel` | 学习得到的 reward 模型 | 使用 reward model 时需要；Travel 直接用环境 reward_fn |
| `ActorRolloutRef` | 三者合并的角色 | 兼容/特殊配置 |

在 Agent-STAR 的 `TaskRunner` 中，默认只登记：

- `Role.ActorRollout`
- `Role.Critic`（虽然 GRPO 不训练 Critic，但映射仍保留）

只有打开 KL 时才额外加入 `Role.RefPolicy`。

### 2.3 Trainer：RayPPOTrainer 和 AgentPPOTrainer

`verl` 的训练器基类是 `RayPPOTrainer`（`verl/trainer/ppo/ray_trainer.py:294`）。它负责：

- 创建资源池和 worker group；
- 加载 dataloader；
- 执行 rollout、reward、advantage、actor update；
- 保存 checkpoint、验证、记录日志。

Agent-STAR 的 `AgentPPOTrainer` 继承它：

```python
class AgentPPOTrainer(RayPPOTrainer):
```

并新增了 Agent/Environment 相关能力：

- `init_envs_and_agents()`：批量创建 `TravelAgentFormat` + `TravelToolEnvironment`；
- `generate_agent_trajectory()`：调用 `AsyncAgentExecutionEngine` 跑多轮 ReAct；
- `fit_agent()`：Agent 版训练循环。

如果配置 `rllm.workflow.use_workflow=True`，`TaskRunner` 会改用 `AgentWorkflowPPOTrainer`，那是由 workflow 类来编排交互流程。

### 2.4 Worker / WorkerGroup / ResourcePool

这是读 verl 时最容易混淆的一组概念。

#### Worker

Worker 是运行在 GPU 上的远程对象。以 FSDP 后端为例：

- `ActorRolloutRefWorker`：负责 Actor/Rollout/Ref 的模型加载与前向/反向；
- `AsyncActorRolloutRefWorker`：异步 rollout 版本，`rollout.mode="async"` 时使用；
- `CriticWorker`：负责 Critic 模型。

#### WorkerGroup

`RayWorkerGroup` 把一组同类型 Worker 组织起来，对外表现成一个“远程调用组”（`verl/single_controller/ray/base.py:255`）。

例如：

```python
metrics = self.actor_rollout_wg.update_actor(batch)
```

看起来是在调用一个对象的方法，实际 `RayWorkerGroup` 会把调用分发到组里的多个 GPU worker 上。`update_actor` 上的装饰器：

```python
@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
def update_actor(self, data: DataProto):
```

就是在告诉 WorkerGroup：这是一个按数据并行方式分发 `DataProto` 的远程方法。

#### 三张映射表

`TaskRunner.run()` 里会构造三样东西（`train_agent_ppo.py:259-305`）：

```python
role_worker_mapping = {
    Role.ActorRollout: ray.remote(actor_rollout_cls),
    Role.Critic: ray.remote(CriticWorker),
}

global_pool_id = "global_pool"
resource_pool_spec = {
    global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
}
mapping = {
    Role.ActorRollout: global_pool_id,
    Role.Critic: global_pool_id,
}
```

分别回答三个问题：

| 变量 | 回答的问题 | 例子 |
|---|---|---|
| `role_worker_mapping` | 这个角色用哪个 Worker 类实现？ | `ActorRollout -> AsyncActorRolloutRefWorker` |
| `resource_pool_spec` | 每个资源池有多少 GPU？ | 单机 8 卡 -> `{"global_pool": [8]}` |
| `mapping` | 这个角色去哪个资源池申请 GPU？ | `ActorRollout -> global_pool` |

`ResourcePoolManager` 把后两者封起来（`ray_trainer.py:82-113`），并在 `init_workers()` 里真正创建 Ray resource pool 和 placement group。

### 2.5 Reward function 和 RewardManager 不是一回事

代码里有两个容易混淆的 `reward_fn`：

1. **Travel 环境里的 `reward_fn`**：`sum_travel_reward_fn` / `macro_travel_reward_fn` / `success_travel_reward_fn` / `planner_r1_reward_fn`；
   - 在 `TravelToolEnvironment.step()` 的终局被调用；
   - 给一条轨迹打 MACRO/SUM/SUCCESS 分数。

2. **verl 的 `reward_fn` / `val_reward_fn`**：`load_reward_manager(...)` 加载的通用 reward manager；
   - 在 `AgentPPOTrainer.fit_agent()` 里，只有当 batch 不存在 `token_level_scores` 时才拿来兜底；
   - Agent-STAR 默认已经由环境写好了 `token_level_scores`，所以通常走不到它。

### 2.6 Advantage / Algorithm

`verl` 把 advantage 估计做成可插拔算法，通过配置选择：

```yaml
algorithm:
  adv_estimator: grpo   # 也可以是 gae / rloo / reinforce_plus_plus 等
```

对应实现在 `verl/trainer/ppo/core_algos.py`：

- `compute_grpo_outcome_advantage()`：GRPO 组内标准化；
- `compute_gae_advantage_return()`：PPO/GAE；
- `compute_rloo_outcome_advantage()`：RLOO；
- 等等。

Agent-STAR 的所有 travel 脚本都设置 `algorithm.adv_estimator=grpo`，`RayPPOTrainer.__init__` 据此把 `use_critic` 设为 `False`（`ray_trainer.py:376-390`），所以默认不创建/不更新 Critic。

### 2.7 DataProto

`DataProto` 是 `verl` 在 controller 和 worker 之间传递数据的容器（`verl.protocol`）。训练 step 中它会携带：

```text
input_ids / prompts / responses
attention_mask / response_mask
old_log_probs / advantages
token_level_scores / token_level_rewards
```

`AgentPPOTrainer._transform_agent_trajectories()` 把轨迹转换成 `DataProto` 后，`actor_rollout_wg.compute_log_prob(batch)`、`actor_rollout_wg.update_actor(batch)` 才能通过 WorkerGroup 在 GPU worker 上分发。

### 2.8 Rollout 引擎和训练后端是两套东西

这是另一个重要区分：

| 层面 | 可选后端 | 代码 |
|---|---|---|
| 训练/反向传播 | FSDP、FSDP2、Megatron | `fsdp_workers.py`、`megatron_workers.py` |
| 生成/rollout | vLLM、SGLang、HF Transformers | `verl/workers/rollout/`、`VerlEngine` |

Agent-STAR 默认训练脚本：

```text
训练：FSDP（actor.strategy 默认 fsdp）
生成：vLLM（actor_rollout_ref.rollout.name=vllm）
```

`AgentPPOTrainer.init_workers()` 创建 `AsyncAgentExecutionEngine` 时，`engine_name="verl"`，内部用 `VerlEngine` 调 `rollout_manager`（vLLM）生成 token；训练更新则由 `actor_rollout_wg.update_actor()` 走 FSDP worker。

---

## 3. Agent-STAR 如何把 verl 接起来

前面已经有一篇 [02-强化学习训练实现分析.md](./02-强化学习训练实现分析.md) 详细走过完整训练链路，这里只提炼 `verl` 相关的装配过程。

```text
train_travel_agent_format.py
  → AgentTrainer.train()
    → AgentTrainer._train_with_verl()
      → TaskRunner.remote().run.remote(...)
        → TaskRunner.run()
          → 选择 Worker 类
          → 构造 role_worker_mapping / resource_pool_spec / mapping
          → 创建 AgentPPOTrainer
          → trainer.init_workers()
          → trainer.fit_agent()
```

### 3.1 TaskRunner 的 strategy 分支

`RL/rllm/trainer/verl/train_agent_ppo.py:192-240`：

```python
if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
    from verl.single_controller.ray import RayWorkerGroup
    from verl.workers.fsdp_workers import (
        ActorRolloutRefWorker,
        AsyncActorRolloutRefWorker,
    )

    actor_rollout_cls = (
        AsyncActorRolloutRefWorker
        if config.actor_rollout_ref.rollout.mode == "async"
        else ActorRolloutRefWorker
    )
    ray_worker_group_cls = RayWorkerGroup

elif config.actor_rollout_ref.actor.strategy == "megatron":
    from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
    from verl.workers.megatron_workers import (
        ActorRolloutRefWorker,
        AsyncActorRolloutRefWorker,
        CriticWorker,
    )

    actor_rollout_cls = (
        AsyncActorRolloutRefWorker
        if config.actor_rollout_ref.rollout.mode == "async"
        else ActorRolloutRefWorker
    )
    ray_worker_group_cls = NVMegatronRayWorkerGroup

else:
    raise NotImplementedError
```

这段只做“选类”：

- `strategy` 决定用 FSDP 家族还是 Megatron 家族；
- `rollout.mode` 决定用同步还是异步 ActorRollout worker；
- 不创建任何 GPU worker。

### 3.2 RayPPOTrainer.init_workers() 真正启动 worker

`verl/trainer/ppo/ray_trainer.py:830-932`：

1. `resource_pool_manager.create_resource_pool()` 创建资源池；
2. 把角色对应的 Worker 类放进 `resource_pool_to_cls`；
3. 用 `create_colocated_worker_cls()` 把同一个资源池里的多个角色类组合起来；
4. 用 `RayWorkerGroup(...)` 创建 worker group，并 `spawn()` 出各个子 group；
5. 调用 `init_model()` 在 GPU 上加载模型；
6. 如果 `rollout.mode == "async"`，再创建 `AgentLoopManager`。

简化后的关键代码：

```python
resource_pool_manager.create_resource_pool()

actor_rollout_cls = RayClassWithInitArgs(
    cls=self.role_worker_mapping[Role.ActorRollout],
    config=self.config.actor_rollout_ref,
    role="actor_rollout",
)
self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls

# ...

for resource_pool, class_dict in self.resource_pool_to_cls.items():
    worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
    wg_dict = self.ray_worker_group_cls(
        resource_pool=resource_pool,
        ray_cls_with_init=worker_dict_cls,
        **wg_kwargs,
    )
    spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
    all_wg.update(spawn_wg)

self.actor_rollout_wg = all_wg["actor_rollout"]
self.actor_rollout_wg.init_model()

if self.config.actor_rollout_ref.rollout.mode == "async":
    self.async_rollout_manager = AgentLoopManager(
        config=self.config,
        worker_group=self.actor_rollout_wg,
    )
```

这就是“为什么 `TaskRunner` 只负责装配，真正的 GPU worker 是在 `trainer.init_workers()` 里创建”的原因。

---

## 4. FSDP、FSDP2、Megatron：训练后端三种选择

### 4.1 先区分：训练后端 vs 生成后端

看到 FSDP/Megatron 时，先提醒自己：

> FSDP/Megatron 是**训练和参数更新**的后端，不是 rollout 生成引擎。

一个完整 Agent-STAR 训练 step 同时用到两套：

```text
1. 生成轨迹：vLLM 生成 assistant token
2. 计算 old_log_prob：FSDP 模型前向
3. 更新 actor：FSDP 模型前向 + 反向 + optimizer
```

它们通过权重同步/resharding 衔接。verl 的 hybrid engine 就是把 Actor（训练）和 Rollout（生成）放在同一个统一资源框架下管理。

### 4.2 FSDP（FSDP1）

#### 是什么

FSDP = **Fully Sharded Data Parallel**，PyTorch 原生的大模型数据并行方案。

核心思想：把模型参数、梯度、优化器状态切分到多张 GPU 上；某层需要计算时，通过 all-gather 把该层参数拼起来；计算完再释放/切回分片。

可以类比成：

> 一本特别厚的书单张桌子放不下，于是把不同章节分给不同桌子保管；谁要读某一章，就把那一章传过来，读完再还回去。

#### 代码里怎么选

默认 Actor 配置 `RL/verl/verl/trainer/config/actor/dp_actor.yaml:17`：

```yaml
# TODO(haibin.lin): switch to fsdp2
strategy: fsdp
```

Agent-STAR 的 travel 脚本没有覆盖 `actor_rollout_ref.actor.strategy`，所以默认走 **FSDP**（FSDP1），不是 FSDP2。

#### 代码中的 device mesh 和 sharding strategy

`RL/verl/verl/workers/fsdp_workers.py:82-101`：

```python
def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh(
            device_name,
            mesh_shape=(world_size,),
            mesh_dim_names=["fsdp"],
        )
    else:
        device_mesh = init_device_mesh(
            device_name,
            mesh_shape=(world_size // fsdp_size, fsdp_size),
            mesh_dim_names=["ddp", "fsdp"],
        )
    return device_mesh


def get_sharding_strategy(device_mesh):
    if device_mesh.ndim == 1:
        sharding_strategy = ShardingStrategy.FULL_SHARD
    elif device_mesh.ndim == 2:
        sharding_strategy = ShardingStrategy.HYBRID_SHARD
    else:
        raise NotImplementedError(...)
    return sharding_strategy
```

- `device_mesh`：把 GPU 组织成几维网格；
- 1D mesh：所有卡组成一个 FSDP group，`FULL_SHARD`，每张卡都分到参数分片；
- 2D mesh：`["ddp", "fsdp"]`，`HYBRID_SHARD`，组内全分片、组间复制；
- `fsdp_size=-1` 时默认走 1D 全分片。

#### 实际包装模型

`RL/verl/verl/workers/fsdp_workers.py:373-387`：

```python
fsdp_strategy = self.config.actor.strategy
if fsdp_strategy == "fsdp":
    actor_module_fsdp = FSDP(
        actor_module,
        cpu_offload=cpu_offload,
        param_init_fn=init_fn,
        auto_wrap_policy=auto_wrap_policy,
        device_id=get_device_id(),
        sharding_strategy=sharding_strategy,  # zero3
        mixed_precision=mixed_precision,
        sync_module_states=True,
        device_mesh=self.device_mesh,
        use_orig_params=self.config.actor.fsdp_config.get("use_orig_params", False),
        forward_prefetch=self.config.actor.fsdp_config.get("forward_prefetch", False),
    )
```

这里用的是 `torch.distributed.fsdp.FSDP`，也就是 FSDP1 的 API。

`fsdp_version()`（`verl/utils/fsdp_utils.py:394-400`）通过类型判断区分版本：

```python
def fsdp_version(model):
    if isinstance(model, FSDP):
        return 1
    elif isinstance(model, FSDPModule):
        return 2
    else:
        return 0
```

### 4.3 FSDP2

#### 是什么

FSDP2 是 PyTorch 新一代 FSDP 实现，核心 API 是 `fully_shard` / `FSDPModule`。

和 FSDP1 的区别（先记住这几个关键词即可）：

| 维度 | FSDP1 | FSDP2 |
|---|---|---|
| 核心 API | `FSDP(...)` 包装整个模型 | `fully_shard(module)` 逐模块应用 |
| 参数表示 | `FlatParameter` | `DTensor`（按参数分片） |
| 包装粒度 | auto wrap policy / 整个模型 | 每个 transformer layer + root |
| 显存/混合精度策略 | `MixedPrecision` / `CPUOffload` | `MixedPrecisionPolicy` / `CPUOffloadPolicy` |
| 代码入口 | `fsdp_workers.py:374-387` | `fsdp_workers.py:388-409`、`fsdp_utils.py:483-506` |

#### 代码里的 FSDP2 分支

`RL/verl/verl/workers/fsdp_workers.py:388-409`：

```python
elif fsdp_strategy == "fsdp2":
    assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=True,
    )
    if role == "actor" and fsdp_config.offload_policy:
        cpu_offload = CPUOffloadPolicy(pin_memory=True)
        self._is_offload_param = False
        self._is_offload_optimizer = False
    else:
        cpu_offload = None if role == "actor" else CPUOffloadPolicy(pin_memory=True)

    fsdp_kwargs = {
        "mesh": fsdp_mesh,
        "mp_policy": mp_policy,
        "offload_policy": cpu_offload,
        "reshard_after_forward": fsdp_config.reshard_after_forward,
    }
    full_state = actor_module.state_dict()
    apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
    fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
    actor_module_fsdp = actor_module
```

`apply_fsdp2()`（`RL/verl/verl/utils/fsdp_utils.py:483-506`）会找到需要分片的 transformer layer，对每层调用 `fully_shard`，最后对整个模型再调用一次：

```python
for idx, module in enumerate(modules):
    fully_shard(module, **fsdp_kwargs)

fully_shard(model, **fsdp_kwargs)  # fsdp2 will not reshard_after_forward for root module
```

`fsdp2_load_full_state_dict()` 负责把完整 state dict 加载到已经分片的模型里。

#### 什么时候用 FSDP2

- PyTorch 版本要求较高（代码断言 PyTorch >= 2.4）；
- 想要更细粒度的按模块分片、配合 `DTensor` / `reshard_after_forward`；
- 如果配置写 `actor_rollout_ref.actor.strategy=fsdp2`，还会要求 critic strategy 也是 `fsdp` 或 `fsdp2`。

注意：在当前 Agent-STAR 默认脚本里，**没有启用 FSDP2**，因为 `dp_actor.yaml` 默认 `strategy: fsdp`。

### 4.4 Megatron

#### 是什么

Megatron-LM 是 NVIDIA 的大型语言模型训练框架，主打**多维并行**：

- **TP（Tensor Parallel）**：把单层矩阵乘法按张量维度切到多张卡；
- **PP（Pipeline Parallel）**：把模型的不同层切成多个 stage，像流水线一样前后传递；
- **DP（Data Parallel）**：不同卡处理不同 batch 的数据；
- **CP（Context Parallel）**：把长序列的上下文维切分；
- **EP（Expert Parallel）**：MoE 模型把不同 expert 放到不同卡；
- **Virtual Pipeline Parallel**：把一个 stage 再拆成多个 chunk，减少流水线气泡。

FSDP 主要解决“模型参数太大，单卡放不下”；Megatron 则更强调“用 TP/PP/CP/EP 把大模型高效地拆到很多卡上”，尤其适合超大模型和 MoE。

#### 代码里的入口

`TaskRunner` 中：

```python
elif config.actor_rollout_ref.actor.strategy == "megatron":
    from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
    from verl.workers.megatron_workers import (
        ActorRolloutRefWorker,
        AsyncActorRolloutRefWorker,
        CriticWorker,
    )

    actor_rollout_cls = (
        AsyncActorRolloutRefWorker
        if config.actor_rollout_ref.rollout.mode == "async"
        else ActorRolloutRefWorker
    )
    ray_worker_group_cls = NVMegatronRayWorkerGroup
```

`RL/verl/verl/workers/megatron_workers.py:98-117` 里初始化 Megatron 的并行组：

```python
torch.distributed.init_process_group(
    backend=get_nccl_backend(),
    timeout=datetime.timedelta(seconds=self.config.get("nccl_timeout", 600)),
    init_method=os.environ.get("DIST_INIT_METHOD", None),
)
get_torch_device().set_device(rank)

mpu.initialize_model_parallel(
    tensor_model_parallel_size=self.config.actor.megatron.tensor_model_parallel_size,
    pipeline_model_parallel_size=self.config.actor.megatron.pipeline_model_parallel_size,
    virtual_pipeline_model_parallel_size=self.config.actor.megatron.virtual_pipeline_model_parallel_size,
    pipeline_model_parallel_split_rank=None,
    use_sharp=False,
    context_parallel_size=self.config.actor.megatron.context_parallel_size,
    expert_model_parallel_size=self.config.actor.megatron.expert_model_parallel_size,
    expert_tensor_parallel_size=self.config.actor.megatron.expert_tensor_parallel_size,
    nccl_communicator_config_path=None,
)
```

WorkerGroup 也换成 Megatron 版（`verl/single_controller/ray/megatron.py:26-45`）：

```python
class NVMegatronRayWorkerGroup(RayWorkerGroup, MegatronWorkerGroup):
    def __init__(self, resource_pool, ray_cls_with_init, **kwargs):
        super().__init__(resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init, **kwargs)
        self._megatron_rank_info = self.execute_all_sync(method_name="get_megatron_rank_info")
        self._megatron_global_info = ray.get(
            self.execute_rank_zero_async(method_name="get_megatron_global_info")
        )
```

它比普通 `RayWorkerGroup` 多做了 Megatron rank/global info 查询，方便后续按 TP/PP/DP 等并行组正确分发数据。

Actor 更新也换成 Megatron 版本：`RL/verl/verl/workers/actor/megatron_actor.py:601-658` 的 `update_policy(dataloader)` 会遍历 `DataProto`，调用 `forward_backward_batch(...)`，最后 `actor_optimizer.step()`。

#### 什么时候用 Megatron

- 模型特别大（几十 B、几百 B、MoE），FSDP 单卡/单机显存放不下或效率不够；
- 需要 TP/PP/CP/EP 组合并行；
- 环境里有 `megatron-core` / Megatron-LM 相关依赖；
- 当前 Agent-STAR 默认脚本不走 Megatron；需要显式配置 `strategy: megatron` 和对应 `megatron` 配置。

### 4.5 三种后端对比

| 维度 | FSDP | FSDP2 | Megatron |
|---|---|---|---|
| 核心目的 | 把模型参数/梯度/优化器状态切到多卡 | FSDP 的新一代实现，按模块/参数分片 | 多维并行训练超大模型 |
| 主要并行 | FSDP 分片（`FULL_SHARD` / `HYBRID_SHARD`） | `fully_shard` + `DTensor` | TP + PP + DP + CP + EP（+ 虚拟 PP） |
| 代码入口 | `fsdp_workers.py:374-387` | `fsdp_workers.py:388-409`、`fsdp_utils.py:483-506` | `megatron_workers.py`、`megatron_actor.py` |
| WorkerGroup | `RayWorkerGroup` | `RayWorkerGroup` | `NVMegatronRayWorkerGroup` |
| 依赖 | PyTorch | PyTorch >= 2.4（建议更新版本） | `megatron-core` / Megatron-LM |
| 典型场景 | 常规 7B/13B/70B 级别模型 | 想要更细粒度分片和更低显存 | 超大模型、MoE、超大集群 |
| Agent-STAR 默认 | ✅ 默认 `strategy: fsdp` | 需显式改配置 | 需显式改配置并装依赖 |

---

## 5. 读 verl 代码的推荐路线

如果你要顺着代码读一遍，建议按这个顺序：

```text
1. RL/rllm/trainer/agent_trainer.py
   看 AgentTrainer 如何把任务交给 TaskRunner

2. RL/rllm/trainer/verl/train_agent_ppo.py
   看 TaskRunner.run():
   - strategy 分支选 Worker 类
   - role_worker_mapping / resource_pool_spec / mapping
   - 创建 AgentPPOTrainer
   - init_workers() / fit_agent()

3. RL/verl/verl/trainer/ppo/ray_trainer.py
   看 Role、ResourcePoolManager、RayPPOTrainer.init_workers()

4. RL/verl/verl/single_controller/ray/base.py
   看 RayWorkerGroup 如何创建/管理多个 Ray worker，如何分发方法调用

5. RL/verl/verl/workers/fsdp_workers.py
   看 FSDP vs FSDP2 如何包装模型、sharding strategy、device mesh

6. RL/verl/verl/workers/megatron_workers.py
   看 Megatron 的 TP/PP/CP/EP 初始化和 MegatronPPOActor 更新

7. RL/verl/verl/workers/actor/dp_actor.py
   RL/verl/verl/workers/actor/megatron_actor.py
   看 update_policy() 里 loss、backward、optimizer.step()

8. RL/verl/verl/trainer/ppo/core_algos.py
   看 compute_grpo_outcome_advantage / compute_policy_loss 等算法实现
```

---

## 6. 常见误解

### 误解 1：`role_worker_mapping` 就是“创建 worker”

不是。它只是“角色 → Worker 类”的登记表。真正创建 worker 在 `trainer.init_workers()` 里。

### 误解 2：`resource_pool_spec` 和 `mapping` 是一回事

不是：

- `resource_pool_spec`：资源池本身有多少 GPU；
- `mapping`：哪个角色去哪个资源池要 GPU；
- `role_worker_mapping`：哪个角色用哪个 Worker 类。

### 误解 3：FSDP 就是 rollout 引擎

不是。FSDP 负责训练前向/反向；Agent-STAR 的 rollout 走 vLLM（通过 `VerlEngine` / `AsyncLLM`）。两者是两个层面的后端。

### 误解 4：GRPO 一定需要 Critic 和 RefPolicy

不是。GRPO 用组内 reward 做 baseline，不需要 Critic；如果 `use_kl_loss=False` 且 `use_kl_in_reward=False`，也不需要 RefPolicy。Agent-STAR 默认两者都不启用。

### 误解 5：`reward_fn` 都来自 verl

不是。Travel 任务的 reward 是 `TravelToolEnvironment` 里的 `macro_travel_reward_fn` 等；`verl` 的 reward manager 只在没有 `token_level_scores` 时兜底。

---

## 7. 术语速查

| 术语 | 一句话解释 |
|---|---|
| verl | LLM 分布式 RL 训练框架，HybridFlow 的开源实现 |
| rLLM（rllm） | Agent-STAR 在 verl 之上的 Agent/Env RL 训练封装 |
| HybridFlow | 控制层 + Worker 层的混合编程模型 |
| Ray | 分布式计算框架，用来创建远程 Actor 和管理 GPU 资源 |
| Role | verl 里的逻辑角色：Actor、Critic、RefPolicy 等 |
| Worker | 运行在 GPU 上的远程模型进程/对象 |
| WorkerGroup | 一组 Worker 的统一远程调用入口 |
| ResourcePool | Ray 管理的 GPU 资源池 |
| DataProto | verl 在 controller 和 worker 间传递的数据容器 |
| FSDP | PyTorch 完全分片数据并行（FSDP1） |
| FSDP2 | PyTorch 新一代 `fully_shard` 实现 |
| Megatron | NVIDIA 的多维并行训练框架（TP/PP/DP/CP/EP） |
| Rollout | 用当前策略采样生成轨迹 |
| Advantage | 用来衡量某个动作比基线好多少；GRPO 用组内相对优势 |
| Actor | 被训练/更新的策略模型 |
| Critic | 价值模型；PPO 需要，GRPO 不需要 |
| RefPolicy | 参考策略；用于 KL 约束 |
| RewardModel | 学习出的奖励模型；Travel 直接用环境 reward |

---

## 8. 初学者补充：Ray、verl 与这些概念彻底拆解

> 如果你第一次接触 Ray / verl / 分布式训练，建议先读这一节；它不假设你懂 Ray，也不假设你懂分布式训练。

### 8.1 Ray 是什么：先把它和 RL 彻底分开

**Ray 不是强化学习框架，也不是模型训练框架。**  
Ray 是一个**分布式计算框架**，只负责下面这些“基础设施”问题：

- 怎么在多台机器 / 多张 GPU 上启动进程；
- 怎么把某个 Python 类放到远程进程里运行；
- 怎么从主进程调用远程对象的方法；
- 怎么记录“这个远程进程占用了 1 张 GPU”；
- 怎么等远程任务结束并拿到返回值。

它完全不知道什么是 Actor、Critic、GRPO、reward、advantage。

#### 8.1.1 一个最小 Ray 例子

```python
import ray

ray.init()  # 启动/连接 Ray 集群；单机运行时就是本机 Ray 集群

@ray.remote(num_cpus=1)
class Adder:
    def __init__(self, base):
        self.base = base

    def add(self, x):
        return self.base + x

# 1. 在 Ray 里创建一个远程对象（Actor）
actor = Adder.remote(10)

# 2. 调用远程方法；注意 .remote() 只是“提交任务”，不会马上返回结果
future = actor.add.remote(5)

# 3. 用 ray.get 等待并拿结果
print(ray.get(future))  # 输出 15
```

把自己想象成“老板”，Ray 是“外包调度平台”：

| Ray 术语 | 类比 | 在代码里 |
|---|---|---|
| `ray.init()` | 把调度平台启动/连上 | 主进程开始时调用 |
| `@ray.remote` | 给某个类/函数贴上“可远程执行”标签 | `@ray.remote(num_cpus=1)` |
| Actor | 平台里一个真实存在的远程对象，有自己的状态 | `TaskRunner.remote()`、`AsyncActorRolloutRefWorker.remote()` |
| ActorHandle | 你在本地拿到的“遥控器”，不是对象本身 | `runner = TaskRunner.remote()` 里的 `runner` |
| `.remote(...)` | 把调用提交给远程对象，异步执行 | `runner.run.remote(config)`、`worker.update_actor.remote(batch)` |
| `ObjectRef` / future | 一张“取货单”，代表未来会有的结果 | `ref = runner.run.remote(config)` |
| `ray.get(ref)` | 拿取货单去等结果；会阻塞当前进程 | `ray.get(runner.run.remote(config))` |
| `num_cpus` / `num_gpus` | 这个远程对象需要占多少资源 | `@ray.remote(num_cpus=1)` |
| Placement Group | 提前向 Ray 预订一批资源/工位 | `RayResourcePool` / `RayWorkerGroup` 创建时使用 |

#### 8.1.2 Ray 在 Agent-STAR 里的几个实际位置

**（1）TaskRunner 本身是 Ray Actor**

`RL/rllm/trainer/verl/train_agent_ppo.py`：

```python
@ray.remote(num_cpus=1)
class TaskRunner:
    ...
```

`AgentTrainer._train_with_verl()` 里：

```python
runner = TaskRunner.remote()
ray.get(
    runner.run.remote(
        config=self.config,
        agent_class=self.agent_class,
        env_class=self.env_class,
        ...
    )
)
```

翻译成 Ray 语言：

- `TaskRunner.remote()`：在 Ray 里创建一个 `TaskRunner` Actor；
- `runner.run.remote(...)`：把 `TaskRunner.run()` 作为一个远程任务提交给这个 Actor；
- `ray.get(...)`：主进程等待远程任务结束。

**（2）Worker 类也是 Ray Actor 类**

`TaskRunner.run()` 里：

```python
role_worker_mapping = {
    Role.ActorRollout: ray.remote(actor_rollout_cls),
    Role.Critic: ray.remote(CriticWorker),
}
```

注意：`ray.remote(actor_rollout_cls)` 只是把一个普通 Python 类包装成 **Ray ActorClass**，还没有创建实例。真正创建实例是在 `trainer.init_workers()` 里，由 `RayWorkerGroup` 调用 `ActorClass.remote(...)` 创建多个 GPU worker。

**（3）RayWorkerGroup 管理一组 Worker Actor**

`RL/verl/verl/single_controller/ray/base.py` 中 `RayWorkerGroup._init_with_resource_pool()` 会：

- 根据 `resource_pool` 获取 placement group；
- 给每个 worker 设置环境变量 `WORLD_SIZE`、`RANK`、`LOCAL_RANK`；
- 用 `ray_cls_with_init(...)` 创建 worker actor；
- 把 actor handle 存进 `self._workers`。

所以一个 `RayWorkerGroup` 不是 GPU 上的模型工人本身，而是**控制器这边管理一组 worker actor 的“遥控器组”**。

### 8.2 Ray 和 verl 是什么关系

用三层来理解：

```text
┌─────────────────────────────────────────────────────────────┐
│ Agent-STAR / rllm                                           │
│ AgentTrainer、TaskRunner、AgentPPOTrainer、TravelAgentFormat │
│ TravelToolEnvironment、reward_fn、AsyncAgentExecutionEngine  │
└──────────────────────────────┬──────────────────────────────┘
                               │ 使用
┌──────────────────────────────▼──────────────────────────────┐
│ verl                                                        │
│ RL 训练框架：Role、Worker、WorkerGroup、RayPPOTrainer        │
│ DataProto、compute_advantage、GRPO/PPO、FSDP/Megatron worker │
└──────────────────────────────┬──────────────────────────────┘
                               │ 使用
┌──────────────────────────────▼──────────────────────────────┐
│ Ray                                                         │
│ 分布式执行层：Actor、远程调用、ObjectRef、placement group     │
│ GPU 资源调度、多机多进程管理                                 │
└─────────────────────────────────────────────────────────────┘
```

更具体地说：

| 层次 | 它关心什么 | 它不关心什么 |
|---|---|---|
| Ray | 远程进程、CPU/GPU 资源、远程方法调用、消息/对象传输 | 什么是 Actor、Critic、GRPO |
| verl | RL 训练流程、Role/Worker/WorkerGroup、DataProto、算法实现 | 具体业务是否是 Travel Agent |
| rllm / Agent-STAR | Travel Agent 的多轮 ReAct、工具调用、reward、轨迹转换 | 底层 GPU 怎么切分、Ray 怎么调度 |

因此可以这样记：

- **Ray 是基础设施**：管“进程和资源”；
- **verl 是 RL 框架**：管“怎么做强化学习训练”；
- **rllm / Agent-STAR 是业务接入层**：管“Travel Agent 怎么和环境交互”。

### 8.3 强化学习概念 ↔ verl 概念对照表

这一张表是把“RL 书里的词”翻译成“verl 代码里的词”的关键。

| 强化学习里叫什么 | 直觉 | verl 里对应什么 | Agent-STAR 代码位置 |
|---|---|---|---|
| 策略模型 πθ | 要训练、会被更新的那个模型 | `Actor` / `ActorRollout` | `ActorRolloutRefWorker`、`dp_actor.py`、`megatron_actor.py` |
| 采样/生成动作 | 用当前策略生成回答或轨迹 | `Rollout` | `ActorRolloutRefWorker` 的 rollout 部分、vLLM/SGLang/HF |
| 价值函数 V(s) | 评估状态好坏，算 GAE | `Critic` / `CriticWorker` | PPO 才需要；GRPO 不需要 |
| 参考策略 πref | 防止新策略跑太偏，用于 KL | `RefPolicy` | 只有 KL 才需要 |
| 奖励函数 R | 给轨迹打分 | 环境里的 `reward_fn`；或 `RewardModel` | Travel 用 `macro_travel_reward_fn` 等 |
| 优势函数 Â | 比基线好多少 | `Advantage`，由 `adv_estimator` 计算 | `compute_grpo_outcome_advantage` |
| 策略损失 | 用来更新 πθ 的 loss | `compute_policy_loss` | `dp_actor.update_policy` |
| 一个 batch 的数据 | prompt / response / mask / reward | `DataProto` | `AgentPPOTrainer`、`ray_trainer` |
| 训练循环 | 采样→奖励→优势→更新 | `Trainer` | `RayPPOTrainer`、`AgentPPOTrainer.fit_agent` |
| GPU 上的计算进程 | 装模型、做 forward/backward | `Worker` | `ActorRolloutRefWorker`、`CriticWorker` |
| 一组 GPU 计算进程 | 统一调用多个 worker | `WorkerGroup` | `RayWorkerGroup` |
| GPU 资源 | 哪些卡可用 | `ResourcePool` | `ResourcePoolManager`、`RayResourcePool` |
| Agent 与环境的交互流程 | 谁先调用谁、怎么多轮交互 | 由 `Trainer` 或 `Workflow` 编排 | `AgentPPOTrainer` 或 `AgentWorkflowPPOTrainer` |

要特别注意：**不是所有 RL 概念在 verl 里都同时启用**。

例如 Agent-STAR 默认配置：

- 有 `ActorRollout`：策略模型既训练也生成；
- 没有实际使用的 `Critic`：GRPO 不需要价值网络；
- 没有 `RefPolicy`：`use_kl_loss=False`、`use_kl_in_reward=False`；
- 没有 `RewardModel`：Travel 用环境 reward_fn 直接打分；
- 有 `Rollout`：但走的是 vLLM 异步 rollout，不是单独的 `Role.Rollout` 训练组。

### 8.4 逐个拆开：Role、ActorRollout、Critic、RefPolicy、Worker 类

#### 8.4.1 `Role` 是什么？它是不是模型？

不是。`Role` 只是 **verl 里的逻辑角色标签**，本质是一个枚举（字典的 key）：

```python
class Role(Enum):
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
```

它回答的是：“在资源配置表里，这个位置叫 Actor、Critic 还是 RefPolicy？”

`Role` 本身不包含任何模型权重、不执行计算。真正干活的是它映射到的 `Worker` 类。

`TaskRunner` 里三张表的区别再强调一次：

```text
role_worker_mapping[Role.ActorRollout] = ray.remote(AsyncActorRolloutRefWorker)
    ↑ 角色 -> 用哪个 Worker 类

resource_pool_spec["global_pool"] = [8]
    ↑ 资源池 -> 有多少 GPU

mapping[Role.ActorRollout] = "global_pool"
    ↑ 角色 -> 去哪个资源池申请 GPU
```

所以一个 `Role` 要真正变成 GPU 上的进程，需要经过：

```text
Role
  → 查 role_worker_mapping 得到 Worker 类
  → 查 mapping 得到 ResourcePool
  → RayWorkerGroup 在 ResourcePool 里创建 Worker Actor
```

#### 8.4.2 `ActorRollout` 是什么？是两个模型吗？

不是两个模型。`ActorRollout` 表示 **Actor + Rollout 合并的 hybrid engine**：

- 同一个策略模型（同一份权重）既用于训练更新（Actor），也用于生成采样（Rollout）；
- 配置里 `actor_rollout_ref.hybrid_engine=True` 表示使用这种混合引擎；
- `AgentPPOTrainer.__init__` 里还有断言要求 `hybrid_engine=True`。

它和“Actor + Rollout 两个独立模型”的区别：

| 方式 | 模型权重 | 典型用途 |
|---|---|---|
| `Actor` + `Rollout` 分开 | 两份 | 某些解耦部署 |
| `ActorRollout`（hybrid） | 同一份权重 | verl/Agent-STAR 默认，显存更省、同步更直接 |

所以在 `TaskRunner` 中：

```python
role_worker_mapping = {
    Role.ActorRollout: ray.remote(actor_rollout_cls),
    Role.Critic: ray.remote(CriticWorker),
}
```

这里没有单独的 `Role.Rollout`，因为 Actor 和 Rollout 合在 `Role.ActorRollout` 里了。

#### 8.4.3 `ActorRolloutRefWorker` 和 `AsyncActorRolloutRefWorker`

这两个都是 **Worker 类**（真正在 GPU 上加载模型的远程 actor 实现），不是算法，也不是 Role。

先看 `ActorRolloutRefWorker`：它一个类可以扮演多个子角色，具体取决于构造时传入的 `role` 字符串。`RL/verl/verl/workers/fsdp_workers.py:146-150`：

```python
assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]

self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
self._is_ref = self.role in ["ref", "actor_rollout_ref"]
```

含义：

- 如果 `role="actor_rollout"`：它同时负责训练 forward/backward 和 rollout；
- 如果 `role="ref"`：它只作为参考模型；
- 如果 `role="actor_rollout_ref"`：三种能力都打开。

再看 `AsyncActorRolloutRefWorker`：它继承自 `ActorRolloutRefWorker`，是**异步 rollout 版本**（`fsdp_workers.py:1653-1708`）：

- 普通同步版本的 `generate_sequences` 可以直接批量生成；
- 异步版本把 rollout 交给异步 vLLM/SGLang 服务，自己提供 `execute_method`、`generate`、`chat_completion`、`wake_up`、`sleep` 等接口；
- 当配置 `actor_rollout_ref.rollout.mode="async"` 时，`TaskRunner` 就会选择它：

```python
actor_rollout_cls = (
    AsyncActorRolloutRefWorker
    if config.actor_rollout_ref.rollout.mode == "async"
    else ActorRolloutRefWorker
)
```

它不会改变 GRPO/PPO 算法，只是改变“生成 token 的执行方式”：同步批量生成 vs 异步服务生成。

#### 8.4.4 `Critic` 和 `CriticWorker`

`Critic` 是价值网络，用来估计 $V(s)$，在 PPO/GAE 里算 advantage：

```text
GAE: A_t = δ_t + γλ δ_{t+1} + ...
δ_t = r_t + γ V(s_{t+1}) - V(s_t)
```

`verl` 里的 `CriticWorker` 就是加载价值模型并在 GPU 上执行 `compute_values` / `update_critic` 的 Worker。

但在 Agent-STAR 默认的 GRPO 路径里：

```python
algorithm.adv_estimator=grpo
```

`RayPPOTrainer.__init__` 会根据它设置：

```python
if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
    self.use_critic = True
elif ... GRPO ...:
    self.use_critic = False
```

所以：

- `TaskRunner` 仍然会把 `Role.Critic` 写进 `role_worker_mapping`，因为这是通用的静态配置；
- 但 `RayPPOTrainer.init_workers()` 只有在 `self.use_critic=True` 时才真正创建 `critic_wg`；
- GRPO 的 `fit_agent()` 里也不会调用 `update_critic`。

所以**看到 `Role.Critic` 在代码里，不等于这次训练真的用了 Critic**。

#### 8.4.5 `RefPolicy` 是什么？什么时候需要？

`RefPolicy` 是参考策略（reference policy），通常来自 SFT 后的初始模型，用来做 KL 约束：

```text
KL(πθ || πref)
```

`verl` 里只有下面任意一个开关打开时才需要它：

```python
if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
    role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
    mapping[Role.RefPolicy] = global_pool_id
```

- `use_kl_in_reward=True`：把 KL 加到 token-level reward 里；
- `actor.use_kl_loss=True`：把 KL 加到 actor policy loss 里。

Agent-STAR 默认：

```text
actor.use_kl_loss=False
algorithm.use_kl_in_reward=False
```

所以默认不创建 RefPolicy，也不计算 `ref_log_prob`。

#### 8.4.6 `use_workflow` 到底是什么？

`use_workflow` 不是 RL 算法开关，它是 **verl/rllm 选择训练器类型的开关**：

```python
use_workflow = config.rllm.workflow.get("use_workflow", False)

if use_workflow:
    trainer = AgentWorkflowPPOTrainer(...)
else:
    trainer = AgentPPOTrainer(...)
```

两条路线的区别：

| 路径 | Trainer | 谁负责 Agent 和 Env 的交互 | 配置 |
|---|---|---|---|
| `use_workflow=False`（Travel 默认） | `AgentPPOTrainer` | `AgentPPOTrainer.fit_agent()` 直接调用 `generate_agent_trajectory()` | 直接传 `agent_class` + `env_class` |
| `use_workflow=True` | `AgentWorkflowPPOTrainer` | 由 `workflow_class`（例如 `single_turn_workflow`）封装交互流程 | 需要 `workflow_class` / `workflow_args` |

两者**共用同一套 Role、Worker、ResourcePool 和 RL 算法**；区别只是“多轮交互流程由谁编排”。

### 8.5 这些概念怎么组成一次真实训练？

把前面的概念按执行顺序串起来：

#### 第 1 步：配置决定三件事

```yaml
actor_rollout_ref:
  actor:
    strategy: fsdp          # 训练后端：FSDP
  rollout:
    mode: async             # 异步 rollout
    name: vllm              # 生成引擎：vLLM
    n: 8                    # 每个 prompt 采 8 条轨迹

algorithm:
  adv_estimator: grpo       # 优势估计算法：GRPO
  use_kl_in_reward: false   # 不用 KL reward
```

#### 第 2 步：TaskRunner 选择 Worker 类和角色映射

`TaskRunner.run()` 里：

```python
# 1. 选 Worker 类
actor_rollout_cls = (
    AsyncActorRolloutRefWorker
    if config.actor_rollout_ref.rollout.mode == "async"
    else ActorRolloutRefWorker
)
ray_worker_group_cls = RayWorkerGroup

# 2. 角色 -> Worker 类
role_worker_mapping = {
    Role.ActorRollout: ray.remote(actor_rollout_cls),
    Role.Critic: ray.remote(CriticWorker),
}

# 3. 资源池规格
resource_pool_spec = {
    "global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
}

# 4. 角色 -> 资源池
mapping = {
    Role.ActorRollout: "global_pool",
    Role.Critic: "global_pool",
}

# 5. 封装资源管理器
resource_pool_manager = ResourcePoolManager(
    resource_pool_spec=resource_pool_spec,
    mapping=mapping,
)
```

#### 第 3 步：创建 Trainer

```python
trainer = AgentPPOTrainer(
    config=config,
    tokenizer=tokenizer,
    role_worker_mapping=role_worker_mapping,
    resource_pool_manager=resource_pool_manager,
    ray_worker_group_cls=ray_worker_group_cls,
    reward_fn=reward_fn,
    val_reward_fn=val_reward_fn,
    env_class=env_class,
    agent_class=agent_class,
    env_args=env_args,
    agent_args=agent_args,
)
```

此时还没有真正启动 GPU worker，只是把“怎么创建 worker”的配置交给 Trainer。

#### 第 4 步：`init_workers()` 真正创建 GPU Worker

`RayPPOTrainer.init_workers()` 的关键步骤（`RL/verl/verl/trainer/ppo/ray_trainer.py:830-932`）：

```python
# 1. 创建 Ray 资源池
self.resource_pool_manager.create_resource_pool()

# 2. 把角色 Worker 类包装成 Ray 远程类
resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
actor_rollout_cls = RayClassWithInitArgs(
    cls=self.role_worker_mapping[Role.ActorRollout],
    config=self.config.actor_rollout_ref,
    role="actor_rollout",
)
self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls

# 3. 把同一个资源池里的角色组合成 colocated worker，并 spawn WorkerGroup
for resource_pool, class_dict in self.resource_pool_to_cls.items():
    worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
    wg_dict = self.ray_worker_group_cls(
        resource_pool=resource_pool,
        ray_cls_with_init=worker_dict_cls,
        **wg_kwargs,
    )
    spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
    all_wg.update(spawn_wg)

# 4. 取 ActorRollout 的 WorkerGroup，初始化模型
self.actor_rollout_wg = all_wg["actor_rollout"]
self.actor_rollout_wg.init_model()

# 5. 异步 rollout 时创建 AgentLoopManager
if self.config.actor_rollout_ref.rollout.mode == "async":
    self.async_rollout_manager = AgentLoopManager(
        config=self.config,
        worker_group=self.actor_rollout_wg,
    )
```

翻译一下：

- `create_colocated_worker_cls`：把同一个资源池上的多个角色类合成一个 `WorkerDict`，让一个物理 Ray Actor 里可以同时挂多个逻辑角色；
- `RayWorkerGroup(...)`：在 `resource_pool` 上创建一组 Ray Worker Actor；
- `spawn(prefix_set=...)`：根据角色前缀拆出逻辑上的子 WorkerGroup（比如 `actor_rollout`、`critic`）；
- `actor_rollout_wg.init_model()`：远程调用每个 GPU worker 的 `init_model()`，加载 FSDP/Megatron 模型；
- `AgentLoopManager`：异步 rollout 的服务管理器，后面 `VerlEngine` 通过它调用 vLLM 生成。

#### 第 5 步：`fit_agent()` 中使用 WorkerGroup

训练循环里有三类典型调用：

```python
# 1. 生成轨迹：走 AsyncAgentExecutionEngine → VerlEngine → AgentLoopManager → vLLM
final_gen_batch_output, generate_metrics = self.generate_agent_trajectory(...)

# 2. 计算 old_log_prob：WorkerGroup 远程调用 GPU worker 的 compute_log_prob
old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)

# 3. 更新 actor：WorkerGroup 远程调用 GPU worker 的 update_actor
actor_output = self.actor_rollout_wg.update_actor(batch)
```

最值得理解的是第 3 条：

```text
trainer.actor_rollout_wg.update_actor(batch)
        │
        │  RayWorkerGroup 作为“遥控器组”，把方法调用分发给各个 worker
        ▼
Ray GPU Actor #0..N: AsyncActorRolloutRefWorker.update_actor(batch)
        │
        │  每个 worker 在自己的 GPU 上执行
        ▼
fsdp_workers.py / megatron_workers.py 的 update_actor()
        │
        ▼
dp_actor.py / megatron_actor.py 的 update_policy()
        │
        ▼
compute_policy_loss() → backward() → optimizer.step()
```

所以 `actor_rollout_wg` 本身不是 GPU 模型，它只是**控制器侧调用 GPU Worker 的代理 / 遥控器组**。

#### 第 6 步：`@register` 决定“怎么分发”

`verl` 的 Worker 方法上经常有：

```python
@register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
def update_actor(self, data: DataProto):
```

几个常见 `dispatch_mode` 的直觉：

| dispatch mode | 含义 |
|---|---|
| `ONE_TO_ALL` | 每个 worker 都执行一次，例如 `init_model` |
| `DP_COMPUTE_PROTO` | 按数据并行切分 `DataProto`，每个 worker 处理一份数据 |
| `DIRECT_ROLLOUT_METHOD` | 直接调用 rollout 服务，比如异步 vLLM 的 `generate` / `chat_completion` |

`RayWorkerGroup` 会按照装饰器标记，把一次调用拆成多个远程调用并汇总结果。

### 8.6 常见困惑问答

**Q1：Ray 一定要多机多卡吗？**

不是。单机也可以 `ray.init()` 启动本地 Ray 集群；多机只是 Ray 的扩展能力。

**Q2：为什么 `TaskRunner` 自己也是 Ray Actor？**

因为训练启动/装配工作也放到 Ray 集群里执行，主进程只通过 `runner.run.remote(...)` 提交任务并 `ray.get` 等待；这样主进程很简单，配置解析、worker 创建都在 Ray 里完成。

**Q3：`Role` 是模型吗？**

不是。`Role` 是逻辑角色标签（枚举），用于映射表；模型在 `Worker` 里加载。

**Q4：`ActorRollout` 是不是 Actor 和 Rollout 两个模型？**

不是。默认 `hybrid_engine=True`，Actor 和 Rollout 共享同一个策略模型的权重；一个负责训练，一个负责生成。`role_worker_mapping` 里也没有单独的 `Role.Rollout`。

**Q5：`ActorRolloutRefWorker` 和 `AsyncActorRolloutRefWorker` 区别是什么？**

前者是同步/通用 Worker 类；后者继承前者，专门支持异步 rollout（`rollout.mode="async"`），对接异步 vLLM/SGLang 服务。它们不是两种 RL 算法。

**Q6：为什么代码里有 `Role.Critic`，但 GRPO 不用 Critic？**

`TaskRunner` 为了通用性，会把 `Role.Critic` 写进 `role_worker_mapping`；但 `RayPPOTrainer` 根据 `adv_estimator=grpo` 设置 `use_critic=False`，`init_workers()` 只创建实际需要的 worker，所以 GRPO 默认没有 Critic 更新。

**Q7：为什么默认没有 `RefPolicy`？**

因为 KL 的两个开关都关着：`actor.use_kl_loss=False`、`algorithm.use_kl_in_reward=False`。只有需要 KL 时，`TaskRunner` 才把 `Role.RefPolicy` 加进映射。

**Q8：`use_workflow` 会改变 GRPO/PPO 算法吗？**

不会。它只决定用 `AgentPPOTrainer` 还是 `AgentWorkflowPPOTrainer`，即谁负责编排 Agent 和 Env 的交互；底层的 Role、Worker、ResourcePool、GRPO/PPO 算法不变。

**Q9：`role_worker_mapping` / `resource_pool_spec` / `mapping` 到底怎么区分？**

- `role_worker_mapping`：角色 → Worker 类（用哪套代码）；
- `resource_pool_spec`：资源池 → 有多少 GPU（有多少工位）；
- `mapping`：角色 → 资源池（这个岗位去哪个工位区）。

**Q10：`RayWorkerGroup` 是 GPU worker 吗？**

不是。它是控制器侧的“组管理器/遥控器组”，真正执行计算的是它管理的 Ray Actor（GPU worker）。

**Q11：`DataProto` 和 `Trajectory` 有什么区别？**

- `Trajectory` 是 Agent 与环境交互产生的轨迹记录（消息、action、reward 等）；
- `DataProto` 是 verl 传给 Worker 的张量 batch（`input_ids`、`response_mask`、`old_log_probs`、`advantages` 等）。

**Q12：`RewardModel` 和 `reward_fn` 是一回事吗？**

不是。`reward_fn` 可以是普通 Python 函数/规则（Travel 直接用环境里的 MACRO/SUM reward）；`RewardModel` 是一个需要加载权重的模型 worker，通常用于学习出来的 reward model。

### 8.7 最后一张图：所有概念放回原位

```text
Ray 集群
  │
  └─ TaskRunner（Ray Actor，CPU）
       │
       └─ AgentPPOTrainer / AgentWorkflowPPOTrainer（Controller，CPU）
            │
            ├─ role_worker_mapping / resource_pool_spec / mapping
            │      ↓
            ├─ actor_rollout_wg（RayWorkerGroup，控制器侧遥控器组）
            │      ↓
            │   Ray GPU Actors（AsyncActorRolloutRefWorker × N）
            │      ↓
            │   FSDP / Megatron / vLLM 后端
            │
            ├─ critic_wg（只有 PPO/GAE 时）
            │      ↓
            │   CriticWorker × N
            │
            ├─ ref_policy_wg（只有 KL 时）
            │      ↓
            │   ActorRolloutRefWorker(role="ref") × N
            │
            ├─ AgentLoopManager（异步 rollout 时）
            │      ↓
            │   vLLM / SGLang server
            │
            └─ DataProto（batch 数据在 Controller 和 Worker 之间传递）
```

记住一句话：

> **Ray 管“进程和资源”，verl 管“RL 流程和 Worker 抽象”，rllm/Agent-STAR 管“Travel Agent 的任务交互和 reward”。**
