# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""边侧 batch queue 的 UNEMBED 槽位预留契约.

两种数据面共用同一条容量规则, host comm 不得绕过. 回归背景: host comm
曾无条件放行 EMBED, DOWN 在 prefill 积压期间被饿死; UCX 上云端自主
decode 持续发 DOWN, 早期帧缓冲溢出后静默丢帧, unembed 恢复时对被丢
seqno 的 recv 在健康链路上永久等待, 引擎随之冻结.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from vllm.config.lwd import LwdConnectionId
from vllm.v1.core.sched.output import LwdBatchType
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_engine import (
    LWD_EDGE_BATCH_QUEUE_DEPTH,
    LWD_EDGE_HOST_MAX_INSTANCES,
    LWD_EDGE_HOST_SLOTS_PER_INSTANCE,
    LwdEdgeEngineCore,
)
from vllm.v1.lwd_control.control_edge_scheduler.lwd_edge_scheduler import (
    LwdEdgeScheduler,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import LwdC2eNotify

_DP = LwdConnectionId(0, 0, 0)
_QUEUE_SIZES = [
    LWD_EDGE_BATCH_QUEUE_DEPTH,
    LWD_EDGE_HOST_MAX_INSTANCES * LWD_EDGE_HOST_SLOTS_PER_INSTANCE,
]


def _notify() -> LwdC2eNotify:
    return LwdC2eNotify(
        hidden_num_elements=32,
        top_id_ths=[[0]],
        num_accepted_tokens=[1],
        req_ids=["r1"],
        down_seqno=7,
    )


def _capacity_engine(queue_size: int) -> LwdEdgeEngineCore:
    engine = object.__new__(LwdEdgeEngineCore)
    engine.batch_queue = deque(maxlen=queue_size)
    engine.batch_queue_size = queue_size
    engine.scheduler = SimpleNamespace(unembed_notify_queue=deque())
    return engine


@pytest.mark.parametrize("queue_size", _QUEUE_SIZES, ids=["device", "host"])
def test_embed_queue_capacity_reserves_last_slot_for_unembed(queue_size: int):
    """最后一个空闲槽位在 DOWN 待处理时必须留给 UNEMBED. host comm 与
    device comm 的唯一差异是队列深度, 容量规则必须一致."""
    engine = _capacity_engine(queue_size)

    # 空队列: EMBED 可占满
    assert engine._lwd_embed_queue_has_capacity()

    # 剩余 2 槽: 有无 DOWN 都放行
    engine.batch_queue.extend(range(queue_size - 2))
    assert engine._lwd_embed_queue_has_capacity()

    # 剩余 1 槽且无 DOWN: EMBED 可用
    engine.batch_queue.append(queue_size - 2)
    assert engine._lwd_embed_queue_has_capacity()

    # 剩余 1 槽且有 DOWN 待处理: 槽位预留给 UNEMBED (host 绕过的回归点)
    engine.scheduler.unembed_notify_queue.append(_notify())
    assert not engine._lwd_embed_queue_has_capacity()

    # 队列已满: 无容量
    engine.batch_queue.append(queue_size - 1)
    assert not engine._lwd_embed_queue_has_capacity()


def test_schedule_step_forces_unembed_when_last_slot_reserved():
    """容量耗尽且 DOWN 待处理时, 调度步必须转投 UNEMBED."""
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler.unembed_notify_queue = deque([(_DP, _notify())])
    scheduler.lwd_embed_queue_has_capacity = lambda: False

    output = scheduler._lwd_schedule_step()

    batch = output.lwd_batch
    assert batch.batch_type == LwdBatchType.LWD_UNEMBED
    assert batch.seqno == 7
    assert batch.batch_meta.connection_id == _DP
    assert batch.batch_meta.req_ids == ["r1"]
    assert not scheduler.unembed_notify_queue


def test_reserved_slot_keeps_unembed_ahead_of_refills():
    """预留槽位优先于 refill: DOWN 待处理且容量耗尽时 UNEMBED 先行,
    refill 留在 EMBED-first 路径上."""
    scheduler = object.__new__(LwdEdgeScheduler)
    scheduler.unembed_notify_queue = deque([(_DP, _notify())])
    scheduler.lwd_embed_queue_has_capacity = lambda: False
    # 若分支顺序回归成 refill 优先, _lwd_dispatch_refill 会在这里炸掉
    scheduler._lwd_pending_refills = deque(["refill"])

    output = scheduler._lwd_schedule_step()

    assert output.lwd_batch.batch_type == LwdBatchType.LWD_UNEMBED
    assert scheduler._lwd_pending_refills == deque(["refill"])
