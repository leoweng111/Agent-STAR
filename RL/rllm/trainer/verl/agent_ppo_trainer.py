import asyncio
import json
import math
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import reduce
from pprint import pprint
from queue import Queue
from threading import Thread

import numpy as np
import torch
from omegaconf import OmegaConf

from rllm.engine.agent_execution_engine import AsyncAgentExecutionEngine
from rllm.utils import convert_numpy_types
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    RayWorkerGroup,
    ResourcePoolManager,
    Role,
    WorkerType,
    compute_advantage,
    compute_data_metrics,
    compute_response_mask,
    compute_timing_metrics,
    marked_timer,
    reduce_metrics,
)


class AgentPPOTrainer(RayPPOTrainer):
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        reward_fn=None,
        val_reward_fn=None,
        env_class=None,
        agent_class=None,
        env_args=None,
        agent_args=None,
    ):
        super().__init__(config=config, tokenizer=tokenizer, role_worker_mapping=role_worker_mapping, resource_pool_manager=resource_pool_manager, ray_worker_group_cls=ray_worker_group_cls, reward_fn=reward_fn, val_reward_fn=val_reward_fn)
        self.env_class = env_class
        self.agent_class = agent_class
        self.env_args = env_args or {}
        self.agent_args = agent_args or {}

        assert self.config.actor_rollout_ref.hybrid_engine, "Only hybrid engine is supported"
        assert self.config.actor_rollout_ref.rollout.mode == "async", "Only async rollout mode is supported"

        if self.config.rllm.stepwise_advantage.enable:
            print("Using step-level advantage, max_prompt_length and max_response_length will be applied step-wise")
        else:
            print("Using trajectory-level advantage, max_prompt_length and max_response_length will be applied episode-wise")

    def init_workers(self):
        """
        初始化两类“执行设施”，但它们不是同一种东西：

        1) super().init_workers()
           继承自 verl 的 RayPPOTrainer：在 Ray 里创建 GPU WorkerGroup，
           例如 actor_rollout_wg（以及可选的 critic_wg / ref_policy_wg / rm_wg），
           并在 GPU 上加载 FSDP / Megatron 模型；如果 rollout.mode="async"，
           还会创建 self.async_rollout_manager（AgentLoopManager，用来驱动 vLLM）。

        2) self.agent_execution_engine = AsyncAgentExecutionEngine(...)
           Agent-STAR/rllm 额外创建的“CPU 侧 Agent 轨迹调度器”。
           它不是 GPU 模型 worker，而是用来异步调度很多条 Agent/Env 交互：
           给定一批 env/agent 后，按 n_parallel_agents 并发跑 ReAct 轨迹，
           通过 rollout_engine（vLLM）生成 token，最后把轨迹交给训练循环。

        调用时机：TaskRunner.run() 里只调用一次，位于 trainer.fit_agent() 之前。
        """
        # 第一步：创建 Ray GPU worker groups（ActorRollout/Critic/RefPolicy 等），
        # 并在 GPU worker 上初始化模型；同时准备好 vLLM/rollout 服务。
        super().init_workers()

        # 读取 Agent 执行引擎的可选附加参数（config.rllm.agent.engine_args）。
        engine_args = OmegaConf.to_container(self.config.rllm.agent.get("engine_args", {})) or {}
        import os

        # ARPO 是一种“按熵分支”的 rollout 变体（默认关闭）。
        # 普通 GRPO 每个 prompt 采 rollout.n 条（默认 8）；
        # ARPO 由 execution engine 自己分支扩展，所以这里 effective_n=1。
        arpo_enabled = os.getenv("ARPO", "").strip().lower() == "true"
        effective_n = 1 if arpo_enabled else self.config.actor_rollout_ref.rollout.n

        # n_parallel_agents 控制 AsyncAgentExecutionEngine 同时跑多少条轨迹。
        # 默认 = train_batch_size * effective_n = 32 * 8 = 256；
        # 也可以在 engine_args.n_parallel_agents 里手动覆盖。
        n_parallel_agents = engine_args.pop("n_parallel_agents", None) or self.config.data.train_batch_size * effective_n
        print(f"n_parallel_agents: {n_parallel_agents}")

        # 第二步：创建 CPU 侧的异步 Agent 执行引擎。
        # 它持有 tokenizer、agent/env 类、并发度等配置，并连接上一步的 vLLM
        # rollout manager；但此时还没有创建具体的 env/agent 实例
        # （具体实例在每一步的 init_envs_and_agents() 里按 batch 行创建）。
        self.agent_execution_engine = AsyncAgentExecutionEngine(
            rollout_engine=self.async_rollout_manager,  # 上一步创建的 vLLM 异步 rollout 管理器
            config=self.config,
            engine_name="verl",                         # 使用 VerlEngine 调 vLLM
            tokenizer=self.tokenizer,
            model_path=self.config.actor_rollout_ref.model.path,
            max_steps=self.config.rllm.agent.max_steps,  # 单条 ReAct 轨迹最大步数（默认 60）
            max_response_length=self.config.data.max_response_length,
            max_prompt_length=self.config.data.max_prompt_length,
            agent_class=self.agent_class,               # TravelAgentFormat
            agent_args=self.agent_args,                 # tools/parser_name/system_prompt
            env_class=self.env_class,                   # TravelToolEnvironment
            env_args=self.env_args,                     # tools/reward_fn/max_steps
            enforce_max_prompt_length=self.config.rllm.stepwise_advantage.enable,
            trajectory_timeout=self.config.rllm.agent.trajectory_timeout,
            overlong_filter=self.config.rllm.agent.get("overlong_filter", False),
            disable_thinking=self.config.rllm.disable_thinking,
            n_parallel_agents=n_parallel_agents,
            **engine_args,
        )

    def init_envs_and_agents(self, batch, current_training_step=0, validation=False):
        """
        为当前 batch 的每一行创建一套独立的 env + agent 实例，并交给
        self.agent_execution_engine 使用。

        为什么需要这个函数？
        - init_workers() 只创建了“GPU 模型 worker”和“Agent 执行引擎”；
        - 一个训练 step 里，batch 已经被 repeat 成 256 行（32 prompt × 8），
          每一行都要独立跑一条 ReAct 轨迹，因此需要：
            * 256 个 TravelToolEnvironment（各自保存 task、step_count、tools）；
            * 256 个 TravelAgentFormat（各自保存 messages、当前 observation）；
        - 这些 env/agent 都是普通 Python 对象，运行在 TaskRunner/CPU 进程里，
          不是 GPU worker；真正调 GPU 生成 token 的是 agent_execution_engine
          背后的 vLLM rollout manager。

        输入：
          batch.non_tensor_batch["extra_info"]：每一行对应的原始任务 dict；
          current_training_step：当前训练步数，传给 env 供 PLANNER_R1 课程奖励使用；
          validation：是否验证阶段（False=训练，True=验证；会影响 env 行为，
                      例如 TravelToolEnvironment 只在训练时随机注入工具错误）。

        输出/副作用：
          - 返回 envs 列表；
          - 同时把 envs / agents 写进 self.agent_execution_engine，
            供后续 trajectory_generator() 按 idx 取用。
        """
        # batch 的每一行都携带原始样本（extra_info）；tolist() 转成 Python list。
        # 默认 256 行，所以 env_args 里有 256 个任务 dict。
        env_args = batch.non_tensor_batch["extra_info"].tolist()

        # 合并构造参数：config 里的默认参数 + 脚本/AgentTrainer 显式传入的参数；
        # 右边的 self.agent_args / self.env_args 优先级更高（后写覆盖前写）。
        full_agent_args = dict(self.config.rllm.agent.get("agent_args", {})) | self.agent_args
        base_env_args = dict(self.config.rllm.env.get("env_args", {})) | self.env_args

        def _create_env(i):
            # 兼容 extra_info 以 JSON 字符串形式存在的情况。
            if isinstance(env_args[i], str):
                env_args[i] = json.loads(env_args[i])

            # 把“该行任务 + 全局 env 参数 + 当前步数/是否验证”合并后交给
            # TravelToolEnvironment.from_dict()：
            #   - tools / reward_fn / max_steps / current_training_step / validation
            #     会被 from_dict 取出作为构造函数参数；
            #   - 剩下的 org/dest/days/query/local_constraint/budget... 成为 env.task。
            # 每一行都创建独立 env，避免不同轨迹的 step_count / task 互相干扰。
            return i, self.env_class.from_dict({
                **env_args[i],
                **base_env_args,
                "current_training_step": current_training_step,
                "validation": validation,
            })

        def _create_agent(i):
            # 每个 env 配一个独立 agent：独立 messages / current_observation / trajectory。
            # TravelAgentFormat(**full_agent_args) 会初始化 tools、parser 和系统提示。
            return i, self.agent_class(**full_agent_args)

        # print(f"Hitting create env ... ")
        # 用线程池并行创建 256 个 env；envs[idx] 按原 batch 行号放回，保持顺序。
        # Create environments in parallel while preserving order
        envs = [None] * len(env_args)
        with ThreadPoolExecutor(max_workers=64) as executor:
            env_futures = [executor.submit(_create_env, i) for i in range(len(env_args))]
            for future in as_completed(env_futures):
                idx, env = future.result()
                envs[idx] = env

        # print(f"Hitting create agent ... ")
        # 同样并行创建 256 个 agent，并按行号保持顺序。
        # Create agents in parallel while preserving order
        agents = [None] * len(envs)
        with ThreadPoolExecutor(max_workers=64) as executor:
            agent_futures = [executor.submit(_create_agent, i) for i in range(len(envs))]
            for future in as_completed(agent_futures):
                idx, agent = future.result()
                agents[idx] = agent

        # 把 envs/agents 列表交给执行引擎；update_envs_and_agents() 会：
        #   - 保存 self.envs / self.agents；
        #   - 给每个 env 设置 env.idx = idx；
        #   - 后续 trajectory_generator() 按 env_idx 取对应的一对 env/agent 跑轨迹。
        self.agent_execution_engine.update_envs_and_agents(envs, agents)
        return envs

    def fit_agent(self):
        """
        Agent 版训练循环（AgentPPOTrainer 的核心方法）。

        ====================================================================
        一、符号约定（与《RLHF中的GRPO》文档保持一致）
        ====================================================================
        M       : `data.train_batch_size`，每个 training step 取的 Prompt 数量；
                  默认脚本 M = 32。
        G       : `actor_rollout_ref.rollout.n`，每个 Prompt 采样的轨迹/回答数量；
                  默认脚本 G = 8（GRPO 的 group size）。
        B       : `B = M * G`，展开后的 batch 行数（一条轨迹/一行）；
                  默认 B = 32 * 8 = 256。经过 rejection sampling 后 B 可能变小。
        N       : `data.max_response_length`，response 的 padded Token 长度；
                  默认 N = 28*1024 = 28672（文档里的 seq_len）。
        L_prompt: `data.max_prompt_length`，prompt 的 padded Token 长度；
                  默认 2048。
        L_in    : 初始 `batch_dict["input_ids"]` 的最后一维长度。对 Agent-STAR 来说，
                  `RLHFDataset` 会把样本里的 `prompt` 字段（`apply_verl_postprocessing`
                  写入的占位 prompt）用 tokenizer 编码并 left-pad / truncate 到
                  `data.max_prompt_length`，所以默认 `L_in = L_prompt = 2048`。
                  注意：它不是真正的 Travel query 文本（query 在 `extra_info` 里，
                  后面由 Agent 自己转成 user 消息）；这个 `input_ids` 只用于通过
                  verl 通用 dataloader，随后在 fit_agent 里会被 pop 掉。
        S       : stepwise_advantage 模式下，所有轨迹的 step 行数总和（默认不启用）。
        U       : unique uid 的数量，即一个 batch 实际有多少个不同的 Prompt（默认 M）。
        uid     : 每个 Prompt 的唯一 id；同一个 Prompt 的 G 条轨迹共享同一个 uid。
        response_mask: [B, N] 的 mask，assistant token=1，tool/user/padding=0。
        token_level_scores / token_level_rewards: [B, N]，只有每条轨迹最后一个
                      有效 response token 上是终局标量 reward，其余位置为 0。

        ====================================================================
        二、主要数据对象的格式/形状示例
        ====================================================================
        1) `batch_dict`（train_dataloader 每次 yield 出来的一个 dict）：
           - 数据源：训练脚本 `TRAIN_DATA=RL/rllm/data/travel_1107_1K_E4M3H3_1212.jsonl`；
             `prepare_dataset()` 把它注册成：
               RL/rllm/data/datasets/travel_1107_1K_E4M3H3_1212/train_verl.parquet
             再由 `AgentTrainer` 写入 `config.data.train_files`；`verl` 的
             `RayPPOTrainer._create_dataloader()` 创建 `RLHFDataset` 和
             `StatefulDataLoader`，每次 yield 出一个 `batch_dict`；
           - 所以 `batch_dict` 不是 fit_agent 现场从 JSONL 读的，而是 train_dataloader
             按 batch_size（默认 `gen_batch_size=32`，由 train_batch_size × multiplier）
             采样/打乱后 collate 出来的 M 条 Prompt（默认 M=32）；
           - `collate_fn`（`verl/utils/dataset/rl_dataset.py`）规则：
             torch.Tensor 字段 stack 成 `[M, ...]`；非张量字段转成
             `np.ndarray(dtype=object)`，shape [M]。
           - 默认 batch_dict 里的字段：
             * `input_ids`: torch.Tensor [M, L_in]（L_in = max_prompt_length = 2048；
               是占位 prompt 的 token，不是实际 query）
             * `attention_mask`: torch.Tensor [M, L_in]
             * `position_ids`: torch.Tensor [M, L_in]
             * `extra_info`: np.ndarray [M]，元素是原始任务 dict（query/org/dest/...）
             * `prompt` / `reward_model` / `index` 等：非张量字段，np.ndarray [M]
               （具体字段以 `RLHFDataset.__getitem__` 返回为准）
           - `DataProto.from_single_dict(batch_dict)` 会按类型拆分，拆分为张量字段，以及非张量字段：
             * `batch.batch`：dict[str, Tensor]（TensorDict），装所有 Tensor 字段，
               如上述 `input_ids` [M, L_in]、`attention_mask` [M, L_in]、
               `position_ids` [M, L_in]；
             * `batch.non_tensor_batch`：dict[str, np.ndarray]，装非张量字段，
               如 `extra_info` [M]；
             * 此时 `batch` 整体代表“本轮 dataloader 采到的 M 条 Prompt”；
               之后 repeat 后行数变成 B=M*G。
             * 单个 `extra_info[i]` 示例（来自训练 JSONL）：
               {
                 "query": "Could you create a 5-day travel itinerary ...",
                 "org": "Mosinee", "dest": "Minnesota",
                 "days": 5, "date": ["2022-01-14", ...],
                 "visiting_city_number": 2, "people_number": 1,
                 "local_constraint": {"house rule": null, ...},
                 "budget": 4100, "level": "easy", "id": "easy_ma7tqj"
               }
           - `batch.batch` 的作用：
             1. 初始：装 dataloader 预处理出来的占位 prompt token 张量；
             2. `batch.pop(...)` 后：这些占位字段被删掉，等待 `generate_agent_trajectory`
                的真实轨迹把新张量 `union` 进来；`non_tensor_batch` 里的 `uid` /
                `extra_info` 保留下来，用来对齐样本；
             3. 最终：装 `input_ids` [B, L_prompt+N]、`responses` [B,N]、
                `response_mask` [B,N]、`token_level_scores` [B,N]、
                `old_log_probs` [B,N]、`advantages` [B,N] 等，供
                `compute_advantage` 和 GPU Worker 使用。
        2) repeat G 次后：
           - `batch.batch` 的每个张量第一维 M -> B（B = M * G）；
           - `batch.non_tensor_batch["uid"]`: shape [M] -> [B]；
             同一 Prompt 的 G 个 uid 相同，且 interleave=True 让它们相邻；
           - `extra_info`: shape [M] -> [B]，同一 Prompt 的 G 行内容相同。
        3) `final_gen_batch_output`（`generate_agent_trajectory()` 返回的 DataProto）：
           - `batch.batch["input_ids"]`:       [B, L_prompt + N]
           - `batch.batch["attention_mask"]`:  [B, L_prompt + N]
           - `batch.batch["position_ids"]`:    [B, L_prompt + N]
           - `batch.batch["prompts"]`:         [B, L_prompt]
           - `batch.batch["responses"]`:       [B, N]
           - `batch.batch["response_mask"]`:   [B, N]
           - `batch.batch["token_level_scores"]`: [B, N]，float32
           - 其中 `token_level_scores[i, resp_len-1] = trajectory_reward[i]`；
             例：一条 120 token 的轨迹，score_batch 形如
             `[0, 0, ..., 0, r]`（只有第 120 个位置是 r，其余为 0）。
           - `generate_metrics` 是一个普通 dict，示例：
             {
               "traj/steps_mean": 12.3,
               "traj/reward_time_mean": 0.42,
               "tool/SearchFlight": 2.1,
               "termination/ENV_DONE": 240,
               ...
             }
        4) `reward_tensor`（在 fit_agent 的 adv 块里）：
           - 默认 Agent-STAR 路径：
             `reward_tensor = batch.batch["token_level_scores"]`，shape [B, N]；
           - 对某个 uid 取 `uid_rewards = reward_tensor[uid_mask].sum(-1)`：
             shape [G]（因为 [G, N] 沿最后一维求和）；得到这一组 G 条轨迹的标量 reward。
           - `full_sequence_score = token_level_scores.sum(-1)`：shape [B]。
        5) `old_log_prob`（`compute_log_prob()` 返回的 DataProto）：
           - `old_log_probs`: [B, N]
           - `entropys`: [B, N]
           - 合并后 `batch.batch["old_log_probs"]` 为 [B, N]。
        6) `compute_advantage()` 之后：
           - `batch.batch["advantages"]`: [B, N]
           - `batch.batch["returns"]`: [B, N]
           - `batch.batch["token_level_rewards"]`: [B, N]

        ====================================================================
        三、token_level_scores 到底从哪里来？
        ====================================================================
        默认 Agent-STAR（Travel）路径：
          1. `TravelToolEnvironment.step()` 在 done 时调用 `self.reward_fn`
             （如 `macro_travel_reward_fn`），得到标量 reward；
         2. `agent_execution_engine.compute_trajectory_reward()` 把这条轨迹的
             所有 step reward 求和，得到 `token_result["trajectory_reward"]`；
         3. `_transform_agent_trajectories()` 创建 `score_batch = zeros([B, N])`，
             对第 i 条轨迹：
                 `score_batch[i, resp_len - 1] = traj_scores[i]`
             然后作为 `token_level_scores` 放进 `final_gen_batch_output`；
         4. `fit_agent()` 里 `batch = batch.union(final_gen_batch_output)` 后，
             `batch.batch["token_level_scores"]` 已经存在；
         5. 所以 `if "token_level_scores" not in batch.batch` 为 False，
             走 `else`：`reward_tensor = batch.batch["token_level_scores"]`。
             默认不会调用 `self.reward_fn(batch)` 来重新打分。
        只有 batch 里没有 `token_level_scores` 时（比如其他不使用环境
        trajectory reward 的任务），才会 fallback 到 `self.reward_fn(batch)`。
        注意：这里的 `self.reward_fn` 是 verl 的 reward manager，不是
        `TravelToolEnvironment` 里的 `reward_fn`。

        ====================================================================
        四、一个训练 step 的主流程
        ====================================================================
          1. 从 train_dataloader 取一个 prompt batch（M=32）；
          2. 给每个 prompt 生成 uid，并按 rollout.n=8 repeat 成 B=256 行；
          3. init_envs_and_agents()：为每行创建 env/agent（256 套）；
          4. generate_agent_trajectory()：跑 ReAct rollout，得到轨迹并转成 DataProto；
          5. 可选：DAPO rejection sampling、stepwise advantage；
          6. 重算 old_log_probs；可选计算 ref_log_probs；
          7. token_level_rewards = token_level_scores；
          8. compute_advantage()：默认走 GRPO 组内 advantage；
          9. actor_rollout_wg.update_actor()：更新策略参数；
         10. 可选验证、保存 checkpoint、打日志。
        """
        from verl.utils.tracking import Tracking

        # logger 负责把 metrics 写到 console / swanlab / wandb 等后端。
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        # global_steps 记录“已经完成了多少个训练 step”，用于日志、验证频率、
        # 保存频率和 curriculum reward（PLANNER_R1 会读 current_training_step）。
        self.global_steps = 0

        # 如果配置了 resume checkpoint，这里会把模型/优化器/step 状态恢复回来。
        # load checkpoint before doing anything
        self._load_checkpoint()

        # 训练开始前先跑一次验证集（默认 val_before_train=True）。
        # 如果 val_only=True，只做验证就返回，不进入训练循环。
        # perform validation before training
        import time

        start_time = time.time()
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate_agent()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        print(f"Time taken to validate agent: {time.time() - start_time}")
        # 从 step 1 开始计数（step 0 是初始验证）。
        # we start from step 1
        self.global_steps += 1

        # 外层循环：遍历整个训练集 total_epochs 次（脚本默认 5）。
        for epoch in range(self.config.trainer.total_epochs):
            pprint(f"epoch {epoch}, step {self.global_steps} started")

            # 内层循环：train_dataloader 每次给一个 batch 的 prompt 数据，默认为 M=32
            for batch_dict in self.train_dataloader:
                # 输入来源：train_dataloader 由 `RayPPOTrainer._create_dataloader()` 创建，
                # 它读取 `TRAIN_DATA` 对应的 train_verl.parquet（默认是
                # RL/rllm/data/travel_1107_1K_E4M3H3_1212.jsonl 注册后的 parquet）。
                # `batch_dict` 是这个 dataloader 本轮 collate 出来的 M 条 Prompt（默认 M=32）；
                # 值可能是 Tensor 或 np.ndarray：
                #   input_ids:      [M, L_in]，L_in = max_prompt_length = 2048
                #                   （是 apply_verl_postprocessing 写进去的占位 prompt token，
                #                    不是实际 Travel query；真实 query 在 extra_info 里）
                #   attention_mask: [M, L_in]
                #   position_ids:   [M, L_in]
                #   extra_info:     np.ndarray [M]，每个元素是一个任务 dict
                # DataProto.from_single_dict 会按类型拆分：
                #   - batch.batch：dict[str, Tensor]，装 input_ids/attention_mask/position_ids 等；
                #   - batch.non_tensor_batch：dict[str, np.ndarray]，装 extra_info/prompt 等；
                # 此时 `batch` 整体代表“本轮 dataloader 采到的 M 条 Prompt”，
                # `batch.batch` 是其中的张量部分，后续会被替换/补充为 rollout 生成的数据。
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # 给每个原始 prompt 生成一个唯一 uid。
                # 此时 batch.batch 还是 [M, ...]；uid 是 shape [M]、dtype=object 的 np.ndarray。
                # 这个 uid 是 GRPO 分组的关键：同一个 prompt 采出的多条轨迹共享同一个 uid，
                # compute_grpo_outcome_advantage() 会按 uid 把同一组轨迹放在一起做均值/标准差。
                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)

                # ARPO 是另一种 rollout 策略：它不提前把 batch repeat 成 G 份，
                # 而是让 execution engine 在采样时按熵分支，生成多条轨迹后再扩展 batch。
                import os

                arpo_enabled = os.getenv("ARPO", "").strip().lower() == "true"
                if not arpo_enabled:
                    # 默认 GRPO 路径：把每个 prompt 复制 G=rollout.n（默认 8）份。
                    # 形状变化：[M, ...] -> [B, ...]，其中 B = M*G = 32*8 = 256；
                    # interleave=True 让同一 prompt 的 G 行相邻（[p0 x8, p1 x8, ...]），
                    # batch.non_tensor_batch["uid"] 从 [M] 变成 [B]，同组共享同一个 uid；
                    # extra_info 也从 [M] 变成 [B]，同一 prompt 的 G 行内容相同。
                    # GRPO：按 n = rollout.n 展开 batch 成 B * n
                    batch = batch.repeat(
                        repeat_times=self.config.actor_rollout_ref.rollout.n,
                        interleave=True,
                    )

                # metrics 是普通 dict[str, float/Any]，记录本 step 的训练指标；
                # timing_raw 是 dict[str, float]，marked_timer() 会把各阶段耗时累计进去。
                metrics = {}
                timing_raw = {}

                # dataloader 里的 input_ids / attention_mask / position_ids 是给普通文本训练用的；
                # 把它们从 batch.batch 中 pop 掉（删除），避免后面与 rollout 重新生成的
                # [B, L_prompt+N] 张量 union 时发生 key 冲突。
                batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])

                with marked_timer("step", timing_raw):
                    # ------------------------------------------------------------
                    # 阶段 1：为 batch 里每一行创建一套 env + agent。
                    # 默认 batch 已经被 repeat 成 256 行，所以这里会创建 256 个
                    # TravelToolEnvironment 和 TravelAgentFormat。
                    # current_training_step 传给 env，供 PLANNER_R1 课程奖励使用。
                    # ------------------------------------------------------------
                    self.init_envs_and_agents(batch, current_training_step=self.global_steps)

                    # ------------------------------------------------------------
                    # 阶段 2：生成轨迹，并把轨迹转成 DataProto。
                    #
                    # 默认（stepwise_advantage.enable=False）走 else 分支：
                    #   generate_agent_trajectory()
                    #     -> AsyncAgentExecutionEngine.trajectory_generator()
                    #       -> 每条样本跑多轮 ReAct（模型调用 + 工具调用）
                    #     -> _transform_agent_trajectories()
                    #       -> token_level_scores / response_mask / input_ids ...
                    #
                    # 返回的 final_gen_batch_output 是“生成数据”的 DataProto，
                    # 之后通过 batch.union(...) 和原始 prompt 的 uid/extra_info 合并。
                    # ------------------------------------------------------------
                    if self.config.rllm.stepwise_advantage.enable:
                        # 可选的 step-level advantage 路径（当前 travel 脚本默认关闭）。
                        # generate_agent_steps 会把每个中间 step 也当成一条训练样本返回；
                        # 形状：original batch 行数 B=256；返回的 final_gen_batch_output 行数
                        # S = 所有轨迹的 step 总数（S 通常 != B）；
                        # meta_info["repeat_counts"] 是 list[int]，长度 B，每项是某条轨迹的 step 数；
                        # sample_level_repeat 后原始 batch 行数 B -> S，才能和生成结果按行 union。
                        final_gen_batch_output = self.generate_agent_steps(timing_raw=timing_raw, meta_info=batch.meta_info, uids=batch.non_tensor_batch["uid"])
                        repeat_counts = final_gen_batch_output.meta_info["repeat_counts"]
                        # need to repeat to make shape match
                        batch = batch.sample_level_repeat(repeat_counts)
                        final_gen_batch_output.meta_info.pop("repeat_counts", None)  # no longer needed after this
                        # batch needs to be padded to divisor of world size, we will pad with everything masked out
                        batch = batch.union(final_gen_batch_output)
                        batch = self._pad_dataproto_to_world_size(batch=batch)
                    else:
                        # 默认轨迹级路径：每个 prompt 采 G=8 条完整轨迹，每条轨迹一个终局 reward。
                        # 返回：
                        #   final_gen_batch_output: DataProto，tensor 形状示例：
                        #     input_ids        [B, L_prompt + N]
                        #     attention_mask   [B, L_prompt + N]
                        #     position_ids     [B, L_prompt + N]
                        #     prompts          [B, L_prompt]
                        #     responses        [B, N]
                        #     response_mask    [B, N]
                        #     token_level_scores [B, N]
                        #     其中 token_level_scores[i, resp_len-1] = trajectory_reward[i]，
                        #     例如一条 120 token 的轨迹是 [0, ..., 0, r]。
                        #   generate_metrics: 普通 dict，示例：
                        #     {"traj/steps_mean": 12.3, "traj/reward_time_mean": 0.42,
                        #      "tool/SearchFlight": 2.1, "termination/ENV_DONE": 240, ...}

                        # final_gen_batch_output: DataProto
                        # ├─ batch: TensorDict（dict-like）
                        # │    ├─ "input_ids":          Tensor [B, L_prompt + N]
                        # │    ├─ "attention_mask":     Tensor [B, L_prompt + N]
                        # │    ├─ "position_ids":       Tensor [B, L_prompt + N]
                        # │    ├─ "prompts":            Tensor [B, L_prompt]
                        # │    ├─ "responses":          Tensor [B, N]
                        # │    ├─ "response_mask":      Tensor [B, N]
                        # │    └─ "token_level_scores": Tensor [B, N]
                        # ├─ non_tensor_batch: {}（默认这条轨迹数据里为空）
                        # └─ meta_info: {}

                        # 能不能把它看成 dict？
                        #
                        # 不能直接把它当成普通 dict，但可以把它近似看成“结构化 dict”。
                        # final_gen_batch_output 本身不是 dict；
                        # final_gen_batch_output.batch 是 TensorDict，它才是“key -> Tensor”的 dict-like 容器；
                        # final_gen_batch_output.non_tensor_batch 是“key -> np.ndarray”的 dict；
                        # final_gen_batch_output.meta_info 是普通 dict。

                        print(f"Hitting generate agent trajectory")
                        final_gen_batch_output, generate_metrics = self.generate_agent_trajectory(timing_raw=timing_raw, meta_info=batch.meta_info)
                        # ARPO 路径（当前默认关闭）：
                        # ARPO 的 execution engine 会针对一个 env 返回多条分支轨迹，
                        # 最大条数是 rollout.n（默认 8）。原始 batch 只有 M=32 行，
                        # 需要按每个 prompt 8 条扩展到 B=256 行，才能和生成结果按行对齐。
                        # 形状：repeat_counts 长度 M=32，每个元素=8；
                        # sample_level_repeat 后 batch 行数 M -> B=256。
                        # ARPO: gen_batch 的 batch_size = B * rollout.n，需要把原始 batch 也扩展到相同大小
                        if arpo_enabled:
                            max_rollouts = self.config.actor_rollout_ref.rollout.n
                            repeat_counts = np.full(len(batch.batch), max_rollouts, dtype=np.int32)
                            batch = batch.sample_level_repeat(repeat_counts)
                        # union 后：
                        #   - batch.non_tensor_batch 保留原来的 uid/extra_info（长度 B）；
                        #   - batch.batch 增加 input_ids/attention_mask/position_ids/
                        #     prompts/responses/response_mask/token_level_scores（长度 B）；
                        # 默认 token_level_scores 已经在 final_gen_batch_output 里，来源见 docstring 第三节。
                        batch = batch.union(final_gen_batch_output)
                        metrics.update(generate_metrics)

                    # ------------------------------------------------------------
                    # 阶段 3：可选计算 Critic 的 value。
                    # - PPO/GAE：use_critic=True，需要 Critic 估计 V(s)，后面算 GAE；
                    # - GRPO：adv_estimator=grpo 时 RayPPOTrainer 会把 use_critic=False，
                    #   所以这一步默认跳过，不占 Critic 计算。
                    # ------------------------------------------------------------
                    # compute values
                    # 如果 use_critic=True（PPO/GAE 才需要）：
                    #   `values` 是 critic_wg 返回的 DataProto，其中 `values` 形状为 [B, N]；
                    #   union 后 batch.batch["values"] 为 [B, N]。
                    # GRPO 默认 use_critic=False，不执行这里。
                    if self.use_critic:
                        with marked_timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    # ------------------------------------------------------------
                    # 阶段 4：计算/获取 reward，并做可选的 DAPO rejection sampling。
                    #
                    # 一个重要区分：
                    # - Travel 环境的终局 reward 已经在 rollout 阶段写进 batch.batch["token_level_scores"]；
                    #   它的 shape 是 [B, T]，只有每条轨迹最后一个 token 有 reward，其余为 0。
                    # - 这一段的 rejection sampling 只是按 uid 检查“这一组是否全对/全错”，
                    #   不是重新给 token 打 reward。
                    # ------------------------------------------------------------
                    with marked_timer("adv", timing_raw):
                        # 如果配置了独立的 RewardModel（Role.RewardModel），
                        # 这里让 reward model worker 给 batch 打分并 union 到 batch。
                        # Travel 默认 use_rm=False，直接用环境 reward_fn，不走这里。
                        # compute scores using reward model and/or reward function
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        # token_level_scores 的来源（默认 Agent-STAR/Travel）：
                        #   1. TravelToolEnvironment.step() 在 done 时调用 env 的 reward_fn
                        #      （macro_travel_reward_fn 等）得到标量 reward；
                        #   2. agent_execution_engine 把各 step reward 求和成 trajectory_reward；
                        #   3. _transform_agent_trajectories() 将 token_level_scores 构造为
                        #      [B, N]，并把第 i 条轨迹的 reward 放到 score_batch[i, resp_len-1]；
                        #   4. final_gen_batch_output 里已经带有该 key，union 后就在 batch.batch 中。
                        # 因此默认会走 else 分支：直接取 batch.batch["token_level_scores"]（[B, N]），
                        # 不会重新调用 self.reward_fn(batch)。注意这里的 self.reward_fn 是 verl
                        # 的 reward manager（兜底用），不是 TravelToolEnvironment 里的 reward_fn。
                        # 只有 batch 里没有 token_level_scores（例如其他未把 reward 写入轨迹的任务）
                        # 才会走 fallback：reward_tensor = self.reward_fn(batch)（通常也是 [B, N]）。
                        # reward tensor for env-based trajectory data can be obtained by processing the trajectories
                        if "token_level_scores" not in batch.batch:
                            reward_tensor = self.reward_fn(batch)
                            batch.batch["token_level_scores"] = reward_tensor
                        else:
                            reward_tensor = batch.batch["token_level_scores"]  # [B, N]；filled in by environment collected trajectory transformation

                        # Rejection sampling based on rewards
                        # Group rewards by uid
                        # 1) 按 uid 分组：同一 prompt 的 rollout.n 条轨迹共享同一个 uid。
                        # 2) 对每条轨迹，把 token 维的 token_level_scores 求和，得到轨迹标量 reward。
                        # 3) 判断每组是否“全失败”或“全成功”：
                        #    - 全失败组：组内所有 reward <= 0，组内 advantage 全 0，没有学习信号；
                        #    - 全成功组：组内所有 reward >= maximum_reward，组内 advantage 也全 0；
                        #    - 只保留部分成功、部分失败的组。
                        # 注意：即使 rejection_sample.enable=False，这里也会统计 solve_none/solve_all/
                        # solve_partial 指标用于观察，只是不会真的删除样本。
                        # 形状/类型：
                        #   uids: np.ndarray [B]（每个 rollout 行的 uid）
                        #   unique_uids: np.ndarray [U]（不同 prompt 的 uid，默认 U=M=32）
                        #   valid_mask: torch.bool [B]（True 表示该行所属组是“部分成功/部分失败”）
                        #   reward_tensor: [B, N]（默认就是 batch.batch["token_level_scores"]）
                        uids = batch.non_tensor_batch["uid"]
                        unique_uids = np.unique(uids)
                        valid_mask = torch.ones(len(uids), dtype=torch.bool)
                        solve_none = 0
                        solve_all = 0

                        # 根据 reward 类型设置“满分”阈值，用来判断全成功组。
                        # 默认 1.0（SUCCESS/其他）；SUM 满分 5；MACRO 满分 3。
                        # maximum_reward 是标量 float。
                        # 注意：PLANNER_R1 没有单独处理，仍按 1.0；当前 DAPO 脚本用 MACRO，不受影响。
                        # Adjust the maximum reward based on the reward type
                        maximum_reward = 1.0
                        if os.getenv("REWARD_TYPE", "") == "SUM":
                            maximum_reward = 5.0
                        elif os.getenv("REWARD_TYPE", "") == "MACRO":
                            maximum_reward = 3.0

                        for uid in unique_uids:
                            # uid_mask: [B] bool，选出同一 prompt 的所有 rollout 行（通常 G=8 行）；
                            # uid_rewards = reward_tensor[uid_mask].sum(-1)：
                            #   reward_tensor[uid_mask] 形状 [G, N]；沿 N 求和后得到 [G]
                            #   的轨迹标量 reward（因为只有最后一个 token 非 0）。
                            uid_mask = uids == uid
                            uid_rewards = reward_tensor[uid_mask].sum(-1)  # [G]；Sum rewards for each sequence

                            # Check if all rewards are <= 0 or all are 1 >= for this uid
                            if (uid_rewards <= 0).all():
                                # 这一组全失败：没有正样本/负样本对比，组内 advantage 会是 0。
                                valid_mask[uid_mask] = False
                                solve_none += 1
                            elif (uid_rewards >= maximum_reward).all():
                                # 这一组全成功：组内 reward 全相同，组内 advantage 也会是 0。
                                valid_mask[uid_mask] = False
                                solve_all += 1

                        # Log to metrics
                        metrics["batch/solve_none"] = solve_none
                        metrics["batch/solve_all"] = solve_all
                        metrics["batch/solve_partial"] = len(unique_uids) - solve_none - solve_all

                        # 只有 DAPO 脚本打开 rllm.rejection_sample.enable=True 才真正过滤。
                        # 默认 Agent-STAR 脚本 enable=False，所以下面的过滤块不执行，只保留上面的统计指标。
                        if self.config.rllm.rejection_sample.enable:
                            # 下面先记录过滤前的完整分数统计（mean/max/min），方便观察当前 batch 难度。
                            # stepwise 模式下 fraction 的 score 存在不同的位置，这里分情况取。
                            # log the actual complete training rewards before rejection sampling
                            token_level_rewards = None  # for metrics calculation
                            if self.config.rllm.stepwise_advantage.enable:
                                is_pad_step = batch.non_tensor_batch["is_pad_step"]
                                non_pad_step_indices = np.where(is_pad_step == False)[0]
                                non_pad_steps = batch.select_idxs(non_pad_step_indices)
                                is_last_step = non_pad_steps.non_tensor_batch["is_last_step"]
                                valid_last_step_indices = np.where(is_last_step == True)[0]
                                last_step_batch = batch.select_idxs(valid_last_step_indices)
                                token_level_rewards = last_step_batch.batch["token_level_scores"]
                            else:
                                token_level_rewards = batch.batch["token_level_scores"]
                            # full_sequence_score: [B]；对每个样本沿 N 维求和，得到轨迹标量分。
                            full_sequence_score = token_level_rewards.sum(-1)
                            metrics["critic/full-score/mean"] = torch.mean(full_sequence_score).detach().item()
                            metrics["critic/full-score/max"] = torch.max(full_sequence_score).detach().item()
                            metrics["critic/full-score/min"] = torch.min(full_sequence_score).detach().item()

                            # 如果整批都被判定为“全对/全错”，没有任何有效组，就跳过这个 batch，
                            # 直接 continue 去 dataloader 取下一个 batch（本 step 不更新参数）。
                            # If no valid samples remain, skip this batch and get a new one
                            if not valid_mask.any():
                                continue

                            # 只保留 valid_mask=True 的行。
                            # valid_mask 是 [B] 的 bool 张量；batch[valid_mask] 后行数从 B
                            # 变成 B_valid（B_valid <= B），batch.batch 里所有 [B, ...] 张量第一维
                            # 也变为 B_valid，non_tensor_batch 的 uid/extra_info 同步变短。
                            # Filter batch to keep only valid samples
                            batch = batch[valid_mask]

                            if self.config.rllm.stepwise_advantage.enable and self.config.rllm.stepwise_advantage.mode == "broadcast":
                                # stepwise_advantage=enable 且 mode="broadcast" 时的特殊处理：
                                # 每个 prompt 有多个 step 行，需要保证：
                                #   1) 每个 uid 的 last step（终局）和中间 step 都能对上；
                                #   2) 行数是 world_size 的整数倍，才能平均分给每个 DP rank。
                                # batch now only contains steps with valid uids
                                # filter out padding steps
                                is_pad_step = batch.non_tensor_batch["is_pad_step"]
                                non_pad_step_indices = np.where(is_pad_step == False)[0]
                                batch = batch.select_idxs(non_pad_step_indices)  # This batch only has non_pad steps

                                # need to make sure both number of last steps (number of uids) and number of total steps in the batch (batch size after processing) are all multiples of world size
                                # separate out last step and intermediate steps
                                is_last_step = batch.non_tensor_batch["is_last_step"]
                                valid_last_step_indices = np.where(is_last_step == True)[0]
                                not_last_step_indices = np.where(is_last_step == False)[0]
                                last_step_batch = batch.select_idxs(valid_last_step_indices)  # This batch only has valid last steps
                                non_last_step_batch = batch.select_idxs(not_last_step_indices)

                                # 把 last step 的数量向下取整到 world_size 的倍数，多余的行丢掉，
                                # 保证每个 DP rank 拿到的行数一致。
                                # filter last_step_batch to make sure its multiple of world size
                                num_trainer_replicas = self.actor_rollout_wg.world_size
                                max_batch_size = (
                                    last_step_batch.batch["input_ids"].shape[0]  # 1 per trajectory
                                    // num_trainer_replicas
                                ) * num_trainer_replicas
                                if not max_batch_size:
                                    # 如果连一个完整组都凑不齐，只能跳过当前 batch。
                                    # give up, you got everything either all wrong or right.
                                    continue

                                size_mask = torch.zeros(last_step_batch.batch["input_ids"].shape[0], dtype=torch.bool)
                                size_mask[:max_batch_size] = True
                                last_step_batch = last_step_batch[size_mask]  # filtered last steps

                                # 中间 step 只保留那些其 idx 仍然存在于 last_step_batch 里的，
                                # 避免某条轨迹的 last step 被丢掉后，中间 step 却还留着。
                                # now we go through all the non_last_step_batch and keep everything that has same idxs that exists in the filtered last steps
                                valid_last_step_idxs = last_step_batch.non_tensor_batch["idxs"]
                                non_last_step_idxs = non_last_step_batch.non_tensor_batch["idxs"]
                                non_last_step_mask = np.isin(non_last_step_idxs, valid_last_step_idxs)
                                non_last_step_batch = non_last_step_batch[non_last_step_mask]

                                # 把 last step 和中间 step 重新拼起来，并 pad 到 world_size 的倍数。
                                # concatenate then pad
                                batch = DataProto.concat([last_step_batch, non_last_step_batch])
                                batch = self._pad_dataproto_to_world_size(batch)
                            else:
                                # 普通的轨迹级路径：过滤后行数可能不是 world_size 的整数倍。
                                # RayWorkerGroup 的数据并行分发要求 batch 能被 DP world_size 整除，
                                # 所以向下取整到 world_size 的倍数，扔掉多出来的尾部行。
                                # Round down to the nearest multiple of world size
                                num_trainer_replicas = self.actor_rollout_wg.world_size
                                max_batch_size = (batch.batch["input_ids"].shape[0] // num_trainer_replicas) * num_trainer_replicas
                                if not max_batch_size:
                                    # 过滤后一行都不剩，跳过当前 batch。
                                    # give up, you got everything either all wrong or right.
                                    continue

                                size_mask = torch.zeros(batch.batch["input_ids"].shape[0], dtype=torch.bool)
                                size_mask[:max_batch_size] = True
                                batch = batch[size_mask]

                        # ------------------------------------------------------------
                        # 阶段 5：重算 old_log_probs（以及可选的 ref_log_probs）。
                        #
                        # 为什么叫“recompute”？
                        # 因为 rollout 的 token 可能是 vLLM 异步引擎生成的，它使用的权重版本/
                        # 数值路径和当前训练 actor 不完全一致；在更新 actor 之前，需要先让
                        # 当前 actor 对这批 response 做一次 forward，得到每个 token 的
                        # log π_old(a_t | s_t)。后面算 PPO/GRPO 的 ratio 时要用它做分母。
                        #
                        # 形状：
                        #   old_log_prob（DataProto）:
                        #     old_log_probs: [B, N]
                        #     entropys:      [B, N]
                        #   union 后 batch.batch["old_log_probs"] 为 [B, N]。
                        # ------------------------------------------------------------
                        # recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            # actor_rollout_wg 是 RayWorkerGroup，这里的一次调用会分发到
                            # 所有 GPU worker 上执行 compute_log_prob（FSDP/Megatron 前向）。
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]  # [B, N]
                            response_masks = batch.batch["response_mask"]  # [B, N]
                            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode

                            # 顺便统计策略熵（只用于日志观察，entropy_coeff=0 时不会进入 loss）。
                            # entropy_agg 是标量。
                            entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                            old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                            metrics.update(old_log_prob_metrics)

                            # old_log_prob.batch 里有 "old_log_probs" 和 "entropys"；
                            # entropys 已经算完指标了，pop 掉，只把 old_log_probs union 进 batch。
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)

                            # 如果 rollout 引擎返回了 rollout_log_probs，可以比较它和当前 actor
                            # 重算出的 old_log_probs 的差异，用于观察异步 rollout 的 off-policy 程度。
                            if "rollout_log_probs" in batch.batch.keys():
                                # 形状：
                                #   rollout_old_log_probs: [B, N]
                                #   actor_old_log_probs:   [B, N]
                                #   attention_mask:        [B, L_prompt + N]
                                #   responses:             [B, N]；response_length = N
                                #   response_mask:         attention_mask[:, -N:] => [B, N]
                                #   rollout_probs/actor_probs/rollout_probs_diff: [B, N]
                                #   masked_select 后是一维向量。
                                # TODO: we may want to add diff of probs too.
                                rollout_old_log_probs = batch.batch["rollout_log_probs"]
                                actor_old_log_probs = batch.batch["old_log_probs"]
                                attention_mask = batch.batch["attention_mask"]
                                responses = batch.batch["responses"]
                                response_length = responses.size(1)
                                response_mask = attention_mask[:, -response_length:]

                                rollout_probs = torch.exp(rollout_old_log_probs)
                                actor_probs = torch.exp(actor_old_log_probs)
                                rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                                rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                                rollout_probs_diff_max = torch.max(rollout_probs_diff)
                                rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                                rollout_probs_diff_std = torch.std(rollout_probs_diff)
                                metrics.update(
                                    {
                                        "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                        "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                        "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                    }
                                )

                        # 如果启用了参考策略（比如 actor.use_kl_loss=True 或 use_kl_in_reward=True），
                        # 让 ref_policy_wg 对同样的 response 算 ref_log_probs，供 KL 使用。
                        # 默认 Agent-STAR 配置 use_kl_loss=False、use_kl_in_reward=False，
                        # 所以 use_reference_policy=False，这里跳过。
                        if self.use_reference_policy:
                            # 可选的 Reference Policy 前向：
                            # ref_log_prob 是 DataProto，其中 ref_log_prob: [B, N]；
                            # union 后 batch.batch["ref_log_prob"] 为 [B, N]。
                            # 默认 Travel 配置 use_reference_policy=False，不执行这里。
                            # compute reference log_prob
                            with marked_timer("ref", timing_raw):
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                        # compute rewards with KL penalty if needed

                        # 注意：把 KL penalty 直接加到 reward 上的逻辑在当前 GRPO 路径被注释掉了；
                        # 如果启用 KL，实际是在 dp_actor.py 的 policy loss 里加 KL loss。
                        # Note: This kl penalty applied directly over the rewards is disabled for GRPO. The kl penalty is applied at dp_actor.py
                        # where it is subtracted directly from the policy loss

                        # if not self.config.actor_rollout_ref.actor.use_kl_loss:
                        #     batch, kl_metrics = apply_kl_penalty(batch,
                        #                                        kl_ctrl=self.kl_ctrl,
                        #                                        kl_penalty=self.config.algorithm.kl_penalty)
                        #     metrics.update(kl_metrics)
                        # else:
                        #     batch.batch['token_level_rewards'] = batch.batch['token_level_scores']

                        # 没有额外 KL reward 的情况下，reward 就是环境给出的终局分。
                        # token_level_rewards 和 token_level_scores 形状相同 [B, N]，
                        # 默认只有最后一个 response token 上有标量 reward，其余为 0。
                        batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # stepwise_advantage 可选分支（当前所有 travel 脚本 enable=False）：
                        # - per_step：每个中间 step 用 Monte Carlo return（mc_returns）当 reward，
                        #   并把 uid 换成 step_ids，让每个 step 自己成组；
                        # - broadcast：先把最后一步单独拿出来算 advantage，再广播回所有中间 step；
                        #   所以这里先把 batch 拆成 last_step 和 other_step_batch。
                        if self.config.rllm.stepwise_advantage.enable:
                            if self.config.rllm.stepwise_advantage.mode == "per_step":
                                batch.batch["token_level_rewards"] = batch.batch["mc_returns"]
                                batch.non_tensor_batch["uid"] = batch.non_tensor_batch["step_ids"]

                                is_pad_step = batch.non_tensor_batch["is_pad_step"]
                                non_pad_step_indices = np.where(is_pad_step == False)[0]
                                batch = batch.select_idxs(non_pad_step_indices)  # This batch only has non_pad steps
                            elif self.config.rllm.stepwise_advantage.mode == "broadcast":
                                # In case of step-wise advantage broadcast, we would split out the final steps, then merge again
                                is_last_step = batch.non_tensor_batch["is_last_step"]
                                last_step_indices = np.where(is_last_step == True)[0]
                                other_step_indices = np.where(is_last_step == False)[0]
                                other_step_batch = batch.select_idxs(other_step_indices)
                                batch = batch.select_idxs(last_step_indices)  # This batch only has last steps
                            else:
                                raise ValueError(f"Stepwise advantage mode {self.config.rllm.stepwise_advantage.mode} not supported")

                        # ------------------------------------------------------------
                        # 阶段 6：计算 advantage。
                        #
                        # 这一步在 driver/controller 进程（也就是 TaskRunner 所在的 CPU 进程）执行，
                        # 不需要 GPU；它只操作 batch 里的张量和 uid。
                        #
                        # 默认 algorithm.adv_estimator="grpo"：
                        #   compute_advantage -> compute_grpo_outcome_advantage()
                        #   1) scores = token_level_rewards.sum(dim=-1)  # 每条轨迹一个标量
                        #   2) 按 uid 分组，求组内均值/标准差
                        #   3) A_hat = (r - mean) / (std + eps)
                        #   4) A_{i,g,t} = A_hat * response_mask  # 广播到该轨迹每个 assistant token
                        #
                        # 如果配置 adv_estimator="gae"，才会走 PPO 的 GAE 分支，
                        # 那时才需要前面 Critic 算出的 values。
                        # ------------------------------------------------------------
                        # 形状变化（GRPO 路径）：
                        #   token_level_rewards [B, N] -> token 维 sum(-1) 得到 scores [B]
                        #   -> 按 uid 分组成 [U, G]（通常 U=32, G=8）
                        #   -> A_hat [U, G]（组内标准化）
                        #   -> 广播并乘 response_mask 得到 advantages [B, N]
                        #   returns 也是 [B, N]（GRPO 下与 advantages 相同）。
                        # compute advantages, executed on the driver process
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=self.config.algorithm.norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                        # stepwise_advantage=enable 且 mode="broadcast" 时，把最后一步算出的 advantage
                        # 广播回中间 step，并把两部分重新拼成一个 batch。默认不启用。
                        if self.config.rllm.stepwise_advantage.enable and self.config.rllm.stepwise_advantage.mode == "broadcast":
                            # remove the padded last steps
                            # Merging the separated out steps using the advantage from last steps
                            self._stepwise_advantage_broadcast(batch, other_step_batch=other_step_batch)
                            # batch = batch.merge(other_step_batch)
                            batch = DataProto.concat([batch, other_step_batch])

                    # mask_truncated_samples 默认 False；如果打开，会把最后 attention_mask=1
                    # （即 response 被截断/没有正常结束）的样本从 batch 里删掉。
                    # mask: [B] bool；batch = batch[~mask] 后行数从 B 变成 B_keep。
                    if self.config.rllm.mask_truncated_samples:
                        mask = batch.batch["attention_mask"][:, -1] == 1
                        batch = batch[~mask]

                    # 把 batch 行数 pad 到 DP world_size 的整数倍，保证每个 GPU worker
                    # 能分到同样多的样本；pad 出来的样本通常用全 0 mask 屏蔽掉。
                    # 形状：batch.batch 所有张量第一维 B_keep -> B_pad。
                    batch = self._pad_dataproto_to_world_size(batch=batch)

                    # 把 token 数尽量均衡地分配到各个 DP rank，避免某些 GPU 分到很长的序列
                    # 导致负载不均衡。注意：这个操作会打乱 batch 内部顺序；
                    # 所以必须在 compute_advantage（依赖 uid 分组）之后才做。
                    # 形状不变，但样本顺序会变化。
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    self._balance_batch(batch, metrics=metrics)

                    # 统计全局有效 token 数，后面 update_actor 里用来计算 MFU 等吞吐指标。
                    # global_token_num 是 list[int]，长度 = batch 行数 B_pad；
                    # 每个元素是该样本 attention_mask 求和（有效 prompt+response token 数）。
                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # ------------------------------------------------------------
                    # 阶段 7：更新 Critic（仅 PPO/GAE 需要；GRPO 默认跳过）。
                    # critic_wg 只有在 RayPPOTrainer.__init__ 里 use_critic=True 时
                    # 才会在 init_workers() 中创建。
                    # ------------------------------------------------------------
                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw):
                            # critic_output 是 DataProto，meta_info["metrics"] 是 dict；
                            # reduce_metrics 把各 rank 的指标聚合为 dict。
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # ------------------------------------------------------------
                    # 阶段 8：更新 Actor（真正的策略更新）。
                    #
                    # critic_warmup 是 PPO 里的“先热身 Critic、暂缓更新 Actor”的步数；
                    # Agent-STAR 脚本默认 trainer.critic_warmup=0，所以从 step 1 开始
                    # 每个 step 都会更新 Actor。
                    #
                    # actor_rollout_wg.update_actor(batch) 是 RayWorkerGroup 的远程调用：
                    #   RayWorkerGroup -> 各个 GPU 上的 ActorRolloutRefWorker.update_actor()
                    #   -> dp_actor.py / megatron_actor.py 的 update_policy()
                    #   -> compute_policy_loss() -> backward() -> optimizer.step()
                    # 默认 GRPO 下：
                    #   - advantage 来自 compute_grpo_outcome_advantage()
                    #   - loss 是 clipped policy loss
                    #   - use_kl_loss=False，所以不加 KL loss
                    #   - entropy_coeff=0，所以不加 entropy bonus
                    # ------------------------------------------------------------
                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw):
                            # actor_output 是 DataProto，meta_info["metrics"] 是 dict，
                            # 典型 key 有 actor/pg_loss、actor/pg_clipfrac、actor/ppo_kl、
                            # actor/grad_norm、actor/entropy 等；reduce_metrics 聚合为 dict。
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # ------------------------------------------------------------
                    # 阶段 9：按频率做验证和保存 checkpoint。
                    # 脚本默认 test_freq=10（每 10 step 验证一次）、
                    # save_freq=20（每 20 step 保存一次）。
                    # ------------------------------------------------------------
                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and self.global_steps % self.config.trainer.test_freq == 0:
                        with marked_timer("testing", timing_raw):
                            # _validate_agent() 用 val_dataloader 跑 rollout；返回 dict，
                            # 如 val/test_score/...、val/test_score/pass@k/... 等标量指标。
                            val_metrics: dict = self._validate_agent()
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and self.global_steps % self.config.trainer.save_freq == 0:
                        with marked_timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # ------------------------------------------------------------
                # 阶段 10：收尾——汇总指标、写日志、step++、判断是否结束。
                # ------------------------------------------------------------
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                # 当前 step 完成，步数 +1；下一次验证/保存/curriculum 都会用新的步数。
                self.global_steps += 1

                # total_training_steps 由 Trainer 根据 total_epochs 和 dataloader 长度算出来；
                # 达到总步数后做最终验证并退出 fit_agent()。
                if self.global_steps >= self.total_training_steps:
                    # perform validation after training
                    if self.val_reward_fn is not None:
                        val_metrics = self._validate_agent()
                        pprint(f"Final validation metrics: {val_metrics}")
                        logger.log(data=val_metrics, step=self.global_steps)
                    return

    def _validate_agent(self):
        rewards_lst = []
        data_source_lst = []
        uid_lst = []
        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            test_batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object)
            n_val_samples = self.config.actor_rollout_ref.rollout.val_kwargs.n
            test_batch = test_batch.repeat(repeat_times=n_val_samples, interleave=True)
            test_batch.pop(["input_ids", "attention_mask", "position_ids"])  # these are not needed for environment based interaction
            test_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": False,
                "validate": True,
            }
            self.init_envs_and_agents(test_batch, current_training_step=self.global_steps, validation=True)

            if self.config.rllm.stepwise_advantage.enable:
                test_output_gen_batch = self.generate_agent_steps(meta_info=test_batch.meta_info, uids=test_batch.non_tensor_batch["uid"])
                # for validation, we only need the last step
                is_last_step = test_output_gen_batch.non_tensor_batch["is_last_step"]
                last_step_indices = np.where(is_last_step == True)[0]
                test_output_gen_batch = test_output_gen_batch.select_idxs(last_step_indices)  # This batch only has last steps
            else:
                test_output_gen_batch, _ = self.generate_agent_trajectory(meta_info=test_batch.meta_info)

            test_batch = test_batch.union(test_output_gen_batch)

            reward_tensor = test_batch.batch["token_level_scores"]

            rewards_lst.append(reward_tensor.sum(-1).cpu())
            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))
            uid_lst.append(test_batch.non_tensor_batch["uid"])

        reward_tensor = torch.cat(rewards_lst, dim=0)  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        # evaluate test_score based on data source
        data_source_reward = {}

        # to group for pass@k
        uid_tensor = np.concatenate(uid_lst, axis=0)
        data_source_uid_pass_rates = {}  # data source to {uid: pass or not}

        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]

            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

            # pass@k
            if data_source not in data_source_uid_pass_rates:
                data_source_uid_pass_rates[data_source] = {}

            uid = uid_tensor[i]
            if uid not in data_source_uid_pass_rates[data_source]:
                data_source_uid_pass_rates[data_source][uid] = 0  # default to not pass
            # take highest score
            data_source_uid_pass_rates[data_source][uid] = max(data_source_uid_pass_rates[data_source][uid], reward_tensor[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            # clip rewards to be between 0 and 1
            rewards_array = np.array(rewards)
            rewards_array = np.clip(rewards_array, 0, 1)
            metric_dict[f"val/test_score/{data_source}"] = np.mean(rewards_array)

        for data_source, pass_rates in data_source_uid_pass_rates.items():
            pass_k_lst = []
            for uid, pass_score in pass_rates.items():
                pass_k_lst.append(pass_score >= 1)  # assuming 1 means passed
            metric_dict[f"val/test_score/pass@k/{data_source}"] = np.mean(pass_k_lst)

        return metric_dict

    def generate_agent_trajectory(self, timing_raw=None, meta_info=None):
        """
        Generates agent trajectories by interacting with the environment. Does not close or reset the environment afterwards

        Args:
            envs: The environments in which the agent interacts.
            agents: The agents to use for interation.
            timing_raw: Dictionary to store timing information for profiling.
            meta_info (optional): Metadata for veRL generation.

        Returns:
            DataProto: Representation of the agent's trajectories.
            Dict[str:float]: Metrics for the generation process.
        """
        if timing_raw is None:
            timing_raw = {}
        with marked_timer("collect_trajectory", timing_raw):
            trajectories = []
            if self.async_rollout_mode:
                gen_seq_generator = self.generate_agent_trajectories_async(timing_raw=timing_raw, meta_info=meta_info, mode="Token")
                for _, trajectory in enumerate(gen_seq_generator):
                    trajectories.append(trajectory)
            else:
                raise ValueError("Only async rollout mode is supported")
        # Sort trajectories by their idx, to ensure they are in order.
        trajectories.sort(key=lambda x: x["idx"])

        with marked_timer("transform_trajectory", timing_raw):
            # Transform the raw trajectories into DataProto format.
            final_gen_batch_output, metrics = self._transform_agent_trajectories(trajectories)
        return final_gen_batch_output, metrics

    def generate_agent_steps(self, timing_raw=None, meta_info=None, uids=None):
        """
        Generates agent trajectories by interacting with the environment. Does not close or reset the environment afterwards.

        Returns:
            DataProto: Representation of the last step of agent's trajectories.
            Dict[str:List[DataProto]]: Index of the trajectory to the rest of the steps from the trajectory.
        """
        if timing_raw is None:
            timing_raw = {}
        if uids is None:
            uids = []
        with marked_timer("collect_trajectory", timing_raw):
            steps = []
            gen_seq_generator = self.generate_agent_trajectories_async(timing_raw=timing_raw, meta_info=meta_info, mode="Step")
            for _, trajectory in enumerate(gen_seq_generator):
                steps.append(trajectory)
        # Sort trajectories by their idx, to ensure they are in order.
        steps.sort(key=lambda x: x["idx"])

        with marked_timer("transform_trajectory", timing_raw):
            # Transform the raw trajectories into DataProto format.
            final_gen_batch_output = self._transform_agent_steps(steps, uids=uids)
        return final_gen_batch_output

    def _transform_agent_trajectories(self, trajectories: list[dict]):
        """
        Helper function to transform a list of trajectories into tokenized DataProto format.

        Args:
            trajectories (list of dict): List of trajectories to process.

        Returns:
            DataProto: A structured dataset containing input tokens, masks, and rewards.
        """
        from verl.utils.torch_functional import pad_sequence_to_length

        all_initial_tokens_list = []
        all_response_tokens_list = []
        all_masks_list = []
        traj_scores = []
        chat_completions = []
        traj_metrics = []
        metrics = {}

        for traj in trajectories:
            prompt_tokens = traj["prompt_tokens"]
            response_tokens = traj["response_tokens"]
            # test if trajectory is empty
            assert prompt_tokens.numel() != 0 and response_tokens.numel() != 0, f"Both prompt {prompt_tokens.numel()} and response {response_tokens.numel()} of trajectory shouldn't be empty. Please check make sure environment is working and the config"
            all_initial_tokens_list.append(prompt_tokens)
            all_response_tokens_list.append(response_tokens)
            all_masks_list.append(traj["response_masks"])
            traj_scores.append(traj["trajectory_reward"])
            chat_completions.append(traj["chat_completions"])
            traj_metrics.append(traj["metrics"])

        # Flatten traj_metrics into a dict of lists
        traj_metrics = {k: [d[k] for d in traj_metrics] for k in traj_metrics[0]}
        # Aggregate metrics (mean, min, max)
        for k, v_list in traj_metrics.items():
            v_list = [v for v in v_list if v is not None and v >= 0]
            if not v_list:
                continue
            v_list = np.array(v_list)
            metrics.update(
                {
                    f"traj/{k}_mean": v_list.mean(),
                    f"traj/{k}_min": v_list.min(),
                    f"traj/{k}_max": v_list.max(),
                }
            )

        # Save chat completions to a file
        save_dir = os.path.join(self.config.trainer.default_local_dir, "chat_completions")
        os.makedirs(save_dir, exist_ok=True)

        # tool invocaiton dict 
        from collections import defaultdict 
        try:
            print(f"{self.agent_args}")
            available_tools = self.agent_args.get("tools", []) 
            print(f"Available tools: {available_tools}") 
        except Exception as e:
            print(f"Error getting available tools: {e}")
            available_tools = ["SearchFlight", "SearchCity", "SearchAttraction", "SearchRestaurant", "SearchAccommodation", "GoogleDistanceMatrix"]
        tool_invocation_dict, termination_dict = defaultdict(list), defaultdict(int)

        # Save it into a jsonl files (self.global_steps)
        write_path = os.path.join(save_dir, f"{self.global_steps}.jsonl")  # Default 
        if self.global_steps == 0 or (os.path.exists(write_path) and self.global_steps % self.config.trainer.test_freq == 0): 
            write_path = os.path.join(save_dir, f"{self.global_steps}_eval.jsonl")  
        
        with open(write_path, "w") as f:
            # for chat_completion in chat_completions:
            #     f.write(json.dumps(chat_completion) + "\n")
            for traj in trajectories: 
                msgs = traj["chat_completions"] 
                try:
                    cur_tool_invocation = defaultdict(int) 
                    for msg in msgs[2:]:
                        if msg["role"] == "assistant": 
                            try:
                                tool_call = msg["content"].split("<tool_call>")[1].split("</tool_call>")[0].strip() 
                                tool_call = json.loads(tool_call) 
                                if tool_call["name"] in available_tools: 
                                    cur_tool_invocation[tool_call["name"]] += 1 
                            except:
                                continue 
                    
                    try:
                        query = msgs[1]["content"]
                    except:
                        query = ""
                    
                    try:
                        prediction = msgs[-1]["content"].split("<answer>")[1].split("</answer>")[0].strip()
                    except:
                        prediction = "no plan found"

                    traj_data = {
                        "idx": traj["idx"], 
                        "query": query, 
                        "reward": convert_numpy_types(traj["trajectory_reward"]),  
                        "prediction": prediction,  
                        "step": convert_numpy_types(traj["metrics"]["steps"]),
                        "messages": msgs, 
                        "formatted_plan": convert_numpy_types(traj.get("formatted_plan", [])),
                        "judgement": convert_numpy_types(traj.get("judgement", {})), 
                        "termination": traj["termination"], 
                        # TODO: important! convert numpy types to python types
                        "item": convert_numpy_types(traj.get("item", {}))
                    }
                    termination_dict[traj["termination"]] += 1  

                    f.write(json.dumps(traj_data, ensure_ascii=False) + "\n") 

                    for tool_name in available_tools:
                        tool_invocation_dict[tool_name].append(cur_tool_invocation.get(tool_name, 0))
                except Exception as e: 
                    print(f"[SAVE ERROR] Encounter error for trajectory {traj['idx']}: {e}")
                    import traceback 
                    print(traceback.format_exc()) 
                    continue 

        try:
            for tool_name in available_tools:
                invoke_cnts = tool_invocation_dict.get(tool_name, [])
                tool_invocation_dict[tool_name] = sum(invoke_cnts) / len(invoke_cnts) if len(invoke_cnts) > 0 else 0 
            tool_invocation_dict["total"] = sum(tool_invocation_dict.values()) 
            # Tool analysis
            metrics.update({f"tool/{tool_name}": invoke_cnt for tool_name, invoke_cnt in tool_invocation_dict.items()}) 

            # Termination analysis
            metrics.update({f"termination/{term}": cnt for term, cnt in termination_dict.items()}) 
        except Exception as e:
            print(f"[SWANLAB ERROR] Encounter error for saving swanlab metrics: {e}")

        # left pad prompts
        max_prompt_length = self.config.data.max_prompt_length
        prompts_batch = torch.nn.utils.rnn.pad_sequence(
            [torch.flip(i, dims=[0]) for i in all_initial_tokens_list],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(dims=[1])
        prompts_batch = pad_sequence_to_length(prompts_batch, max_prompt_length, self.tokenizer.pad_token_id, left_pad=True)
        prompts_batch = prompts_batch[:, -max_prompt_length:]

        # right pad responses
        max_response_length = self.config.data.max_response_length
        response_batch = torch.nn.utils.rnn.pad_sequence(
            all_response_tokens_list,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        response_batch = pad_sequence_to_length(response_batch, max_response_length, self.tokenizer.pad_token_id, left_pad=False)
        response_batch = response_batch[:, :max_response_length]

        # input_ids
        trajectory_batch = torch.concat([prompts_batch, response_batch], dim=1)

        # attention mask
        prompt_lengths = torch.as_tensor([len(t) for t in all_initial_tokens_list]).clamp_(min=0, max=max_prompt_length)
        prompt_pos = torch.arange(max_prompt_length).unsqueeze(0)
        prompt_mask = prompt_pos >= (max_prompt_length - prompt_lengths.unsqueeze(1))

        response_lengths = torch.as_tensor([len(t) for t in all_response_tokens_list]).clamp_(min=0, max=max_response_length)
        resp_pos = torch.arange(max_response_length).unsqueeze(0)
        response_mask = resp_pos < response_lengths.unsqueeze(1)

        attention_mask = torch.cat([prompt_mask, response_mask], dim=1).long()

        # loss mask
        traj_mask = torch.nn.utils.rnn.pad_sequence(all_masks_list, batch_first=True, padding_value=0)
        traj_mask = pad_sequence_to_length(traj_mask, max_response_length, 0, left_pad=False)
        traj_mask = traj_mask[:, :max_response_length]

        # position_ids
        position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

        # Place all rewards to last response token (e.g., eos token)
        score_batch = torch.zeros_like(response_batch, dtype=torch.float32)

        for i, score in enumerate(traj_scores):
            resp_len = response_lengths[i]
            if resp_len > 0 and resp_len <= score_batch.shape[1]:
                score_batch[i, resp_len - 1] = score

        tensor_batch = {
            "input_ids": trajectory_batch,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": response_batch,
            "prompts": prompts_batch,
            "token_level_scores": score_batch,
            "response_mask": traj_mask,
        }

        self.visualize_trajectory(DataProto.from_dict(tensors=tensor_batch))

        return DataProto.from_dict(tensors=tensor_batch), metrics

    def visualize_trajectory(self, tensor_batch, sample_idx=0, max_samples=1, mask_key="response_mask"):
        """
        Visualize the trajectory from tensor_batch using the shared visualization utility.
        """
        from rllm.utils.visualization import visualize_trajectories

        if len(tensor_batch) == 0:
            return

        end_idx = min(sample_idx + max_samples, len(tensor_batch))
        indices = list(range(sample_idx, end_idx))

        visualize_trajectories(
            batch=tensor_batch,
            tokenizer=self.tokenizer,
            sample_indices=indices,
            mask_key=mask_key,
            reward_key="token_level_scores",
            show_workflow_metadata=False,
        )

    def generate_agent_trajectories_async(self, timing_raw=None, meta_info=None, mode="Token"):
        """
        Generates agent trajectories asynchronously using the agent execution engine.

        This method runs the asynchronous `trajectory_generator` in a
        separate thread and yields the results synchronously through a queue.
        This allows the main training loop (which might be synchronous) to consume
        asynchronously generated trajectories.

        Args:
            timing_raw (dict, optional): Dictionary to store timing information. Defaults to {}.
            meta_info (dict, optional): Additional metadata for the generation process. Defaults to None.

        Yields:
            Any: Items generated by the `trajectory_generator`, typically
                 representing parts or results of agent trajectories in token format.
        """
        if timing_raw is None:
            timing_raw = {}
        queue = Queue()

        def runner():
            async def consume():
                async for item in self.agent_execution_engine.trajectory_generator(timing_raw=timing_raw, mode=mode, meta_info=meta_info):
                    queue.put(item)
                queue.put(None)  # sentinel to signal done

            asyncio.run(consume())

        Thread(target=runner, daemon=True).start()
        while True:
            item = queue.get()
            if item is None:
                break
            yield item

    def _transform_agent_steps(self, steps: list[dict], uids: np.ndarray):
        from verl.utils.torch_functional import pad_sequence_to_length

        all_prompts_list = []
        all_responses_list = []

        step_numbers = []  # number of steps of each episode, 0 indexed
        all_steps_idx_list = []
        all_steps_is_last_step_list = []
        all_steps_step_num = []  # total number of steps the trajectory this step belongs to have
        all_steps_step_ids = []
        training_rewards = []
        all_mc_returns = []  # Monte Carlo returns for each episode
        # the last step will have reward assigned and be used for advantage calculation

        for episode in steps:
            episode_steps = episode["steps"]
            idx = episode["idx"]
            training_reward = episode["trajectory_reward"]
            mc_returns = episode["mc_returns"]

            all_prompts_list.extend([torch.tensor(self.tokenizer.encode(s["prompt"], add_special_tokens=False), dtype=torch.long) for s in episode_steps])
            all_responses_list.extend([torch.tensor(self.tokenizer.encode(s["response"], add_special_tokens=False), dtype=torch.long) for s in episode_steps])

            step_numbers.append(len(episode_steps) - 1)
            training_rewards.append(training_reward)
            all_mc_returns.extend(mc_returns)

            all_steps_idx_list.extend([idx for _ in range(len(episode_steps))])
            all_steps_is_last_step_list.extend([False for _ in range(len(episode_steps))])
            all_steps_is_last_step_list[-1] = True

            all_steps_step_num.extend([len(episode_steps) for _ in range(len(episode_steps))])
            all_steps_step_ids.extend([f"{uids[idx]}_step{i}" for i in range(len(episode_steps))])

        # left pad prompts
        max_prompt_length = self.config.data.max_prompt_length
        prompts_batch = torch.nn.utils.rnn.pad_sequence(
            [torch.flip(i, dims=[0]) for i in all_prompts_list],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(dims=[1])
        prompts_batch = pad_sequence_to_length(prompts_batch, max_prompt_length, self.tokenizer.pad_token_id, left_pad=True)
        prompts_batch = prompts_batch[:, -max_prompt_length:]

        # right pad responses
        max_response_length = self.config.data.max_response_length
        response_batch = torch.nn.utils.rnn.pad_sequence(
            all_responses_list,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        response_batch = pad_sequence_to_length(response_batch, max_response_length, self.tokenizer.pad_token_id, left_pad=False)
        response_batch = response_batch[:, :max_response_length]

        # input_ids
        complete_step_batch = torch.concat([prompts_batch, response_batch], dim=1)

        # attention mask
        prompt_lengths = torch.as_tensor([len(t) for t in all_prompts_list]).clamp_(min=0, max=max_prompt_length)
        prompt_pos = torch.arange(max_prompt_length).unsqueeze(0)
        prompt_mask = prompt_pos >= (max_prompt_length - prompt_lengths.unsqueeze(1))

        response_lengths = torch.as_tensor([len(t) for t in all_responses_list]).clamp_(min=0, max=max_response_length)
        resp_pos = torch.arange(max_response_length).unsqueeze(0)
        response_mask = resp_pos < response_lengths.unsqueeze(1)

        attention_mask = torch.cat([prompt_mask, response_mask], dim=1).long()

        # loss mask
        traj_mask = attention_mask[:, max_prompt_length:]

        # position_ids
        position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

        # Place all rewards to last response token of each step
        score_batch = torch.zeros_like(response_batch, dtype=torch.float32)
        mc_return_batch = torch.zeros_like(response_batch, dtype=torch.float32)

        step_index = 0
        for i, traj_score in enumerate(training_rewards):
            step_num = step_numbers[i] + 1  # since step_numbers is 0 indexed
            for _ in range(step_num):
                resp_len = response_lengths[step_index]
                if resp_len > 0 and resp_len <= score_batch.shape[1]:
                    score_batch[step_index, resp_len - 1] = traj_score
                    mc_return_batch[step_index, resp_len - 1] = all_mc_returns[step_index]
                step_index += 1
        assert step_index == score_batch.shape[0], f"Number of total steps used should equal to batch size, but got {step_index} and {score_batch.shape[0]}"

        tensor_batch = {
            "input_ids": complete_step_batch,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": response_batch,
            "prompts": prompts_batch,
            "token_level_scores": score_batch,
            "mc_returns": mc_return_batch,
            "response_mask": traj_mask,
        }

        batch_id = str(uuid.uuid4())
        non_tensor_batch = {
            "idxs": np.array(all_steps_idx_list),
            "step_nums": np.array(all_steps_step_num),
            "is_last_step": np.array(all_steps_is_last_step_list),
            "is_pad_step": np.array([False for _ in range(len(all_steps_idx_list))]),
            "batch_id": np.array([batch_id for _ in range(len(all_steps_idx_list))]),  # in case need to differentiate which iteration the step is coming from
            "step_ids": np.array(all_steps_step_ids),
        }

        meta_info = {"repeat_counts": [x + 1 for x in step_numbers]}

        result = DataProto.from_dict(tensors=tensor_batch, non_tensors=non_tensor_batch, meta_info=meta_info)

        # Find indices of last steps for visualization
        last_step_indices = [i for i, is_last in enumerate(non_tensor_batch["is_last_step"]) if is_last]
        if last_step_indices:
            sample_indices = np.random.choice(last_step_indices, size=min(2, len(last_step_indices)), replace=False)
            for idx in sample_indices:
                self.visualize_trajectory(result, sample_idx=idx, max_samples=1)
        return result

    def _stepwise_advantage_broadcast(self, last_step_batch, other_step_batch):
        """
        Broadcast the advantage from last_step_batch to all other steps.
        """

        # NOTE: Currently takes the average of advantages. For GRPO, advantage and returns is uniform for each token so this makes no difference.
        # NOTE: For simplicity, assumes advantage and return is the same, which also holds for GRPO variants
        if "response_mask" not in other_step_batch.batch.keys():
            other_step_batch.batch["response_mask"] = compute_response_mask(other_step_batch)
        if "response_mask" not in last_step_batch.batch.keys():
            last_step_batch.batch["response_mask"] = compute_response_mask(last_step_batch)
        src_indices = last_step_batch.non_tensor_batch["idxs"]
        src_total_steps = last_step_batch.non_tensor_batch["step_nums"]
        tgt_indices = other_step_batch.non_tensor_batch["idxs"]
        src_advantages = last_step_batch.batch["advantages"]
        src_mask = last_step_batch.batch["response_mask"]
        tgt_mask = other_step_batch.batch["response_mask"]

        # Build idx -> scalar advantage
        idx_to_scalar_adv = {}
        for i, idx in enumerate(src_indices):
            mask = src_mask[i].bool()
            scalar = src_advantages[i][mask].mean()

            if self.config.rllm.stepwise_advantage.normalize_by_steps:
                # normalize the advantage against number of steps
                scalar = scalar / src_total_steps[i]
                # reassign the normalized advantage to last_step_batch as well
                last_step_batch.batch["advantages"][i][mask] = scalar

            idx_to_scalar_adv[int(idx)] = scalar

        # Create new tensor for other_step_batch with per-token assignment
        scalar_rows = torch.stack([torch.full_like(tgt_mask[i], fill_value=idx_to_scalar_adv[int(idx)], dtype=torch.float32) for i, idx in enumerate(tgt_indices)])  # shape: (N2, T)

        # Apply the response mask of the target batch
        final_advantage = scalar_rows * tgt_mask

        # Assignment
        other_step_batch.batch["advantages"] = final_advantage
        other_step_batch.batch["returns"] = final_advantage

    def _pad_dataproto_to_world_size(self, batch):
        world_sizes = []
        if self.use_critic and self.critic_wg.world_size != 0:
            world_sizes.append(self.critic_wg.world_size)
        if self.use_reference_policy and self.ref_policy_wg.world_size != 0:
            world_sizes.append(self.ref_policy_wg.world_size)
        if self.use_rm and self.rm_wg.world_size != 0:
            world_sizes.append(self.rm_wg.world_size)
        if self.hybrid_engine:
            if self.actor_rollout_wg.world_size != 0:
                world_sizes.append(self.actor_rollout_wg.world_size)
        else:
            if self.actor_wg.world_size != 0:
                world_sizes.append(self.actor_wg.world_size)
            if self.rollout_wg.world_size != 0:
                world_sizes.append(self.rollout_wg.world_size)
        if not world_sizes:
            return batch

        world_size = reduce(math.lcm, world_sizes)

        original_batch_size = batch.batch["prompts"].shape[0]
        batch, pad_size = pad_dataproto_to_divisor(batch, world_size)

        # for the padded dataproto, make the traj mask to 0. is_last_step also False
        for i in range(pad_size):
            idx = original_batch_size + i
            if "is_last_step" in batch.non_tensor_batch:
                batch.non_tensor_batch["is_last_step"][idx] = False
            if "is_pad_step" in batch.non_tensor_batch:
                batch.non_tensor_batch["is_pad_step"][idx] = True

        return batch

    def shutdown(self):
        if hasattr(self, "agent_execution_engine") and self.agent_execution_engine is not None:
            self.agent_execution_engine.shutdown()
            self.agent_execution_engine = None
