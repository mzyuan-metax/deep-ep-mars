import os
import torch
import torch.distributed as dist
from typing import Callable, List, Tuple, Optional, Union

# noinspection PyUnresolvedReferences
import deep_ep_cpp
# noinspection PyUnresolvedReferences
from deep_ep_cpp import Config, EventHandle
from .utils import EventOverlap
from .fingerprint import check_single_node, local_node_key
from .transport import TransportBackend, resolve_transport


class Buffer:
    """
    The core expert-parallel (EP) communication buffers for Mixture of Experts (MoE) model, which supports:
        - high-throughput intranode all-to-all (dispatch and combine, using NVLink)
        - high-throughput internode all-to-all (dispatch and combine, using RDMA without AR)
        - low-latency all-to-all (dispatch and combine, using RDMA, AR supported)

    Attributes:
        num_sms: the SMs used in high-throughput kernels.
        rank: the local rank number.
        group_size: the number of ranks in the group.
        group: the communication group.
        num_nvl_bytes: the buffer size for intranode NVLink communication.
        num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
        runtime: the C++ runtime.
    """

    num_sms: int = 20

    def __init__(self, group: dist.ProcessGroup,
                 num_nvl_bytes: int = 0, num_rdma_bytes: int = 0,
                 low_latency_mode: bool = False, num_qps_per_rank: int = 1,
                 transport: Optional[Union[str, TransportBackend, Callable]] = None,
                 transport_options: Optional[dict] = None,
                 enforce_single_node: bool = True) -> None:
        """
        Initialize the communication buffer.

        Arguments:
            group: the communication group.
            num_nvl_bytes: the buffer size for intranode NVLink communication.
            num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
            low_latency_mode: whether to enable low-latency mode.
            num_qps_per_rank: the number of QPs for RDMA, the low-latency mode requires that this number equals
                to the number of local experts.
            transport: the transport strategy for cross-rank movement. ``None`` (default) resolves
                via ``deep_ep.transport.resolve_transport`` (``DEEP_EP_TRANSPORT`` env / default
                ``hccl_orchestrated``); a string names a registered/entry-point backend; a
                ``TransportBackend`` subclass or instance is used directly. External plugin
                packages may register backends through the ``deep_ep.transport`` entry-point
                group (see `deep_ep/transport.py`).
            transport_options: options dict forwarded to the transport backend
                (e.g. ``{'timeout_s': 60}``; see the backend's docs).
            enforce_single_node: verify via node fingerprints that all ranks share one physical
                node (the delivered transport is intranode-only); raise otherwise.
        """

        # Mars HTHPCC adaptation: RDMA-backed modes (internode / low-latency)
        # require NVSHMEM (IBGDA), which is unavailable on this stack. Fail
        # fast with a clear message instead of a cryptic C++ assert.
        if num_rdma_bytes > 0 or low_latency_mode:
            raise RuntimeError(
                'DeepEP (Mars HTHPCC): `num_rdma_bytes > 0` / `low_latency_mode=True` require '
                'NVSHMEM (IBGDA), which is unavailable on the Mars HTHPCC stack. '
                'Use intranode mode (num_rdma_bytes=0, low_latency_mode=False) on a single node.')

        # TODO: argument docs
        # Initialize the CPP runtime
        self.rank = group.rank()
        self.group_size = group.size()
        self.group = group
        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.low_latency_mode = low_latency_mode
        self.runtime = deep_ep_cpp.Buffer(self.rank, self.group_size, num_nvl_bytes, num_rdma_bytes, low_latency_mode)

        # Synchronize device IDs
        device_ids = [None, ] * self.group_size
        local_device_id = self.runtime.get_local_device_id()
        dist.all_gather_object(device_ids, local_device_id, group)

        # Synchronize IPC handles
        ipc_handles = [None, ] * self.group_size
        local_ipc_handle = self.runtime.get_local_ipc_handle()
        dist.all_gather_object(ipc_handles, local_ipc_handle, group)

        # Mars HTHPCC adaptation: the upstream NVSHMEM unique-ID synchronization
        # block (IBGDA env setup + `get_local_nvshmem_unique_id` all-gather) is
        # removed — NVSHMEM is unavailable on this stack and the intranode-only
        # path never needs it (RDMA modes are rejected above).
        root_unique_id = None

        # Make CPP runtime available
        self.runtime.sync(device_ids, ipc_handles, root_unique_id)
        assert self.runtime.is_available()

        # --- v1.1: node fingerprint guard (intranode-only contract) ---
        # boot_id/machine-id/hostname fingerprint exchange; a multi-node group
        # cannot use the HCCL-orchestrated intranode transport (internode is an
        # honest gap, AGENTS.md §7). Fail fast with a clear message.
        if enforce_single_node:
            single_node, num_nodes, my_key = check_single_node(self.group)
            if not single_node:
                raise RuntimeError(
                    f'DeepEP (Mars HTHPCC): the EP group spans {num_nodes} physical nodes '
                    f'(node fingerprints differ; this rank: {my_key}). The delivered '
                    f'HCCL-orchestrated transport is intranode-only — see AGENTS.md §7. '
                    f'Pass enforce_single_node=False only for diagnosis.')
        self.node_key = local_node_key()

        # --- v1.1: transport strategy resolution (pluggable backends) ---
        transport_options = dict(transport_options or {})
        if transport is None:
            factory = resolve_transport()
        elif isinstance(transport, str):
            factory = resolve_transport(transport)
        elif isinstance(transport, TransportBackend):
            self.transport = transport
            factory = None
        elif isinstance(transport, type) and issubclass(transport, TransportBackend):
            factory = transport
        elif callable(transport):
            factory = transport
        else:
            raise TypeError(
                f'DeepEP: `transport` must be None, a backend name, a '
                f'TransportBackend subclass/instance, or a factory callable '
                f'(got {type(transport).__name__})')
        if factory is not None:
            self.transport = factory(group=self.group, rank=self.rank,
                                     group_size=self.group_size,
                                     options=transport_options)

        # Mars HTHPCC note: dispatch/combine cross-GPU communication is
        # orchestrated through `self.transport` (default: torch.distributed
        # HCCL backend) — see `_orchestrated_dispatch`/`_orchestrated_combine`
        # and AGENTS.md §1/§5.0. No separate C++ communicator is created.

    @staticmethod
    def set_num_sms(new_num_sms: int) -> None:
        """
        Set the number of SMs to use in high-throughput kernels.

        Arguments:
            new_num_sms: the new number to be set.
        """

        assert new_num_sms % 2 == 0, 'The SM count must be even'
        Buffer.num_sms = new_num_sms

    @staticmethod
    def capture() -> EventOverlap:
        """
        Capture a CUDA event on the current stream, i.e. `torch.cuda.current_stream()`.

        Returns:
            event: the captured event.
        """
        return EventOverlap(EventHandle())

    @staticmethod
    def get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank: int, hidden: int, num_ranks: int, num_experts: int) -> int:
        """
        Get a minimum size requirement for the RDMA buffer. The size calculation will be done with BF16.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_ranks: the number of EP group ranks.
            num_experts: the number of all experts.

        Returns:
            size: the RDMA buffer size recommended.
        """
        return deep_ep_cpp.get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts)

    def get_local_buffer_tensor(self, dtype: torch.dtype, size: Optional[torch.Size] = None,
                                offset: int = 0, use_rdma_buffer: bool = False) -> torch.Tensor:
        """
        Get the raw buffer (slice supported) as a PyTorch tensor.

        Argument:
            dtype: the data type (PyTorch `dtype`) for the tensor.
            size: the slice size (by elements) to get from the buffer.
            offset: the offset of the beginning element.
            use_rdma_buffer: whether to return the RDMA buffer.
        """
        tensor = self.runtime.get_local_buffer_tensor(dtype, offset, use_rdma_buffer)
        if size is None:
            return tensor

        assert tensor.numel() >= size.numel()
        return tensor[:size.numel()].view(size)

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> Config:
        """
        Get a recommended dispatch config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """
        # Intranode
        if num_ranks <= 8:
            return Config(Buffer.num_sms, 6, 256, 6, 128)

        # Internode
        config_map = {
            16: Config(Buffer.num_sms, 16, 288, 20, 128),
            24: Config(Buffer.num_sms, 8, 288, 32, 128),
            32: Config(Buffer.num_sms, 8, 288, 32, 128),
            64: Config(Buffer.num_sms, 20, 288, 28, 128),
            128: Config(Buffer.num_sms, 20, 560, 32, 128),
            144: Config(Buffer.num_sms, 32, 720, 12, 128),
            160: Config(Buffer.num_sms, 28, 720, 12, 128),
        }
        assert num_ranks in config_map, f'Unsupported number of EP ranks: {num_ranks}'
        return config_map[num_ranks]

    @staticmethod
    def get_combine_config(num_ranks: int) -> Config:
        """
        Get a recommended combine config.

        Argument:
            num_ranks: the number of ranks.

        Returns:
            config: the recommended config.
        """
        # Intranode
        if num_ranks <= 8:
            return Config(Buffer.num_sms, 6, 256, 6, 128)

        # Internode
        config_map = {
            16: Config(Buffer.num_sms, 2, 288, 28, 128),
            24: Config(Buffer.num_sms, 1, 288, 20, 128),
            32: Config(Buffer.num_sms, 1, 288, 20, 128),
            64: Config(Buffer.num_sms, 1, 288, 20, 128),
            128: Config(Buffer.num_sms, 1, 560, 12, 128),
            144: Config(Buffer.num_sms, 2, 720, 8, 128),
            160: Config(Buffer.num_sms, 2, 720, 8, 128),
        }
        assert num_ranks in config_map, f'Unsupported number of EP ranks: {num_ranks}'
        return config_map[num_ranks]

    # noinspection PyTypeChecker
    def get_dispatch_layout(self, topk_idx: torch.Tensor, num_experts: int,
                            previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                            allocate_on_comm_stream: bool = False) -> \
            Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, EventOverlap]:
        """
        Calculate the layout required for later communication.

        Arguments:
            topk_idx: `[num_tokens, num_topk]`, dtype must be `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            num_experts: the number of experts.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = \
            self.runtime.get_dispatch_layout(topk_idx, num_experts, getattr(previous_event, 'event', None),
                                             async_finish, allocate_on_comm_stream)
        return num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, EventOverlap(event)

    # noinspection PyTypeChecker
    def dispatch(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                 handle: Optional[Tuple] = None,
                 num_tokens_per_rank: Optional[torch.Tensor] = None, num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
                 is_token_in_rank: Optional[torch.Tensor] = None, num_tokens_per_expert: Optional[torch.Tensor] = None,
                 topk_idx: Optional[torch.Tensor] = None, topk_weights: Optional[torch.Tensor] = None, expert_alignment: int = 1,
                 config: Optional[Config] = None,
                 previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                 allocate_on_comm_stream: bool = False) -> \
            Tuple[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor], Optional[torch.Tensor],
                  Optional[torch.Tensor], List[int], Tuple, EventOverlap]:
        """
        Dispatch tokens to different ranks, both intranode and internode settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA. AR must be disabled.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`, for the first type, the shape must be `[num_tokens, hidden]`,
                and type must be `torch.bfloat16`; for the second type, the first element of the tuple must be shaped as
                `[num_tokens, hidden]` with type `torch.float8_e4m3fn`, the second must be `[num_tokens, hidden // 128]`
                 (requiring divisible) with type `torch.float`.
            handle: an optional communication handle, if set, the CPU will reuse the layout information to save some time.
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            topk_idx: `[num_tokens, num_topk]` with `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            expert_alignment: align the number of tokens received by each local expert to this variable.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: received tokens, the same type and tuple as the input `x`, but the number of tokens equals to the
                received token count.
            recv_topk_idx: received expert indices.
            recv_topk_weights: received expert weights.
            num_recv_tokens_per_expert_list: Python list shaped `[num_local_experts]`, the received token count by
                each local expert, aligned to the input `expert_alignment`.
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_dispatch_config(self.group_size) if config is None else config

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            return self.internode_dispatch(x, handle, num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert,
                                           topk_idx, topk_weights, expert_alignment, config, previous_event, async_finish, allocate_on_comm_stream)

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, is_token_in_rank, send_head = handle
            num_recv_tokens = recv_src_idx.size(0)
            raise RuntimeError(
                'DeepEP (Mars HTHPCC): cached-handle dispatch is not supported by the '
                'HCCL-orchestrated transport (host-side size sync makes the cached-layout '
                'optimization inapplicable); see AGENTS.md §7.')
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, None, None, None, None, EventOverlap(event)
        else:
            assert num_tokens_per_rank is not None and is_token_in_rank is not None and num_tokens_per_expert is not None
            recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head, event = \
                self._orchestrated_dispatch(x, x_scales, topk_idx, topk_weights,
                                            num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert,
                                            expert_alignment, config, previous_event, async_finish)
            handle = (rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, is_token_in_rank, send_head)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, EventOverlap(event)

    # noinspection PyTypeChecker
    def combine(self, x: torch.Tensor, handle: Tuple,
                topk_weights: Optional[torch.Tensor] = None,
                config: Optional[Config] = None,
                previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                allocate_on_comm_stream: bool = False) -> \
            Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Combine (reduce) tokens (addition **without** weights) from different ranks, both intranode and internode
            settings are supported.
        Intranode kernels require all the ranks should be visible via NVLink.
        Internode kernels require the ranks in a node should be visible via NVLink, while the ranks with the same GPU
            index should be visible via RDMA. AR must be disabled.

        Arguments:
            x: `[num_tokens, hidden]` with `torch.bfloat16`, the tokens to send for reducing to its original ranks.
            handle: a must-set communication handle, you can obtain this from the dispatch function.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the tokens' top-k weights for reducing to its original ranks.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            recv_x: the reduced token from its dispatched ranks.
            recv_topk_weights: the reduced top-k weights from its dispatch ranks.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_combine_config(self.group_size) if config is None else config

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            return self.internode_combine(x, handle, topk_weights, config, previous_event, async_finish, allocate_on_comm_stream)

        # NOTES: the second `_` is for the sending side, so we should use the third one
        rank_prefix_matrix, _, channel_prefix_matrix, src_idx, is_recv_token_in_rank, send_head = handle

        # Launch the kernel
        recv_x, recv_topk_weights, event = self._orchestrated_combine(
            x, topk_weights,
            src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head, config,
            previous_event, async_finish)
        return recv_x, recv_topk_weights, EventOverlap(event)

    # =========================================================================
    # Mars HTHPCC orchestrated dispatch/combine (v1.1: pluggable transport
    # strategy; delivered default = HCCL orchestration).
    #
    # Upstream moves payloads through device-side IPC queues; that architecture
    # is non-viable on this stack (AGENTS.md §5.0). Equivalent semantics are
    # implemented here through `self.transport` (default:
    # `HCCLOrchestratedTransport` — torch.distributed HCCL backend + torch
    # ops, host-orchestrated only):
    #   - metadata exchange: transport.gather_int_lists (v1.1: ONE fused
    #     collective for out-counts + expert-counts; v1.0: two
    #     all_gather_object round-trips)
    #   - payload exchange: transport.all_to_all_bytes (uint8 byte streams;
    #     v1.1: deadline-bounded with structured diagnostics; v1.0: bare
    #     all_to_all_single)
    #   - per-token record: [x_row | src_idx(i32) | topk_idx(i64*K) |
    #                        topk_weights(f32*K) | scales(f32*S)]
    # Layout contract matches upstream intranode: received rows grouped by
    # source rank (ascending), tokens ascending within each source group.
    #
    # Deviations from upstream (documented in AGENTS.md §7): no comm/compute
    # stream overlap (single-stream orchestration; `allocate_on_comm_stream`
    # ignored), cached-handle dispatch and num_worst_tokens>0 unsupported.
    # =========================================================================

    @staticmethod
    def _align(value: int, alignment: int) -> int:
        return (value + alignment - 1) // alignment * alignment

    def _orchestrated_dispatch(self, x, x_scales, topk_idx, topk_weights,
                               num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert,
                               expert_alignment, config, previous_event, async_finish):
        num_tokens, hidden = x.shape
        num_ranks = self.group_size
        rank = self.rank
        has_topk = topk_idx is not None
        num_topk = topk_idx.shape[1] if has_topk else 0
        has_scales = x_scales is not None
        if has_scales:
            num_scales = 1 if x_scales.dim() == 1 else x_scales.shape[1]
        else:
            num_scales = 0
        num_experts = num_tokens_per_expert.shape[0]
        num_local_experts = num_experts // num_ranks
        x_bytes = hidden * x.element_size()

        # --- stream/event plumbing (mirror upstream contract, single stream) ---
        if previous_event is not None:
            previous_event.current_stream_wait()

        # --- 1. size exchange: ISSUE first (v1.1 tuning: ONE fused collective
        # via the transport strategy — v1.0 used two all_gather_object
        # round-trips; and when the transport supports split issue/wait, the
        # collective's latency overlaps the packing work below) ---
        my_out_counts = num_tokens_per_rank.cpu().tolist()          # [R] tokens me -> each rank
        my_expert_counts = num_tokens_per_expert.cpu().tolist()     # [E]
        size_tag = 'dispatch.size_exchange'
        _issue = getattr(self.transport, 'issue_gather_int_lists', None)
        _wait = getattr(self.transport, 'wait_gather_int_lists', None)
        gather_handle = (_issue([my_out_counts, my_expert_counts], stage_tag=size_tag)
                         if (_issue is not None and _wait is not None) else None)
        if gather_handle is None:
            gathered = self.transport.gather_int_lists(
                [my_out_counts, my_expert_counts], stage_tag=size_tag)

        # --- 2. pack per-destination segments ---
        # record: x_row | src_idx(4) | [topk_idx(8K) | topk_w(4K)] | [scales(4S)]
        rec = x_bytes + 4 + (num_topk * 12 if has_topk else 0) + (num_scales * 4 if has_scales else 0)
        x_u8 = x.contiguous().view(torch.uint8)
        send_head = torch.full((num_tokens, num_ranks), -1, dtype=torch.int32, device=x.device)
        segments = []
        for d in range(num_ranks):
            tids = is_token_in_rank[:, d].nonzero(as_tuple=True)[0]  # ascending token ids
            n_d = tids.shape[0]
            if n_d == 0:
                segments.append(torch.empty((0, rec), dtype=torch.uint8, device=x.device))
                continue
            send_head[tids, d] = torch.arange(n_d, dtype=torch.int32, device=x.device)
            parts = [x_u8[tids],  # [n_d, x_bytes]
                     tids.to(torch.int32).unsqueeze(1).contiguous().view(torch.uint8)]  # [n_d, 4]
            if has_topk:
                tk = topk_idx[tids]  # [n_d, K] int64
                begin, end = d * num_local_experts, (d + 1) * num_local_experts
                local_idx = torch.where((tk >= begin) & (tk < end), tk - begin,
                                        torch.full_like(tk, -1))
                w = topk_weights[tids]
                w = torch.where(local_idx >= 0, w, torch.zeros_like(w))
                parts += [local_idx.contiguous().view(torch.uint8),
                          w.contiguous().view(torch.uint8)]
            if has_scales:
                sc = x_scales[tids]
                if sc.dim() == 1:
                    sc = sc.unsqueeze(1)
                parts.append(sc.contiguous().view(torch.uint8))
            segments.append(torch.cat(parts, dim=1))  # [n_d, rec]
        send_buf = torch.cat(segments, dim=0).view(-1)  # flat uint8

        # --- 2b. await the size exchange issued in step 1 ---
        if gather_handle is not None:
            gathered = _wait(gather_handle, stage_tag=size_tag)
        out_matrix = torch.tensor([g[:num_ranks] for g in gathered], dtype=torch.int64)     # [src, dst]
        expert_matrix = torch.tensor([g[num_ranks:] for g in gathered], dtype=torch.int64)  # [src, E]

        # per-local-expert received counts (global sum, then aligned)
        global_expert_counts = expert_matrix.sum(dim=0)  # [E]
        my_expert_slice = global_expert_counts[rank * num_local_experts:(rank + 1) * num_local_experts]
        num_recv_tokens_per_expert_list = [self._align(int(c), expert_alignment) for c in my_expert_slice.tolist()]

        # --- 3. payload exchange (transport strategy; v1.1: deadline-bounded,
        # structured diagnostics; v1.0: bare all_to_all_single) ---
        send_counts = [int(out_matrix[rank][d].item()) * rec for d in range(num_ranks)]
        recv_counts = [int(out_matrix[s][rank].item()) * rec for s in range(num_ranks)]
        total_recv_rows = sum(recv_counts) // rec
        recv_buf = torch.empty(sum(recv_counts), dtype=torch.uint8, device=x.device)
        self.transport.all_to_all_bytes(send_buf, recv_buf, send_counts, recv_counts,
                                        stage_tag='dispatch.payload_exchange',
                                        blocking=not async_finish)

        # --- 4. unpack into output tensors ---
        recv_x = torch.empty((total_recv_rows, hidden), dtype=x.dtype, device=x.device)
        recv_src_idx = torch.empty(total_recv_rows, dtype=torch.int32, device=x.device)
        recv_topk_idx = recv_topk_weights = recv_x_scales = None
        if has_topk:
            recv_topk_idx = torch.empty((total_recv_rows, num_topk), dtype=topk_idx.dtype, device=x.device)
            recv_topk_weights = torch.empty((total_recv_rows, num_topk), dtype=topk_weights.dtype, device=x.device)
        if has_scales:
            shape = (total_recv_rows,) if x_scales.dim() == 1 else (total_recv_rows, num_scales)
            recv_x_scales = torch.empty(shape, dtype=x_scales.dtype, device=x.device)

        write_off = 0
        row_off = 0
        for s in range(num_ranks):
            n_s = recv_counts[s] // rec
            if n_s == 0:
                continue
            seg = recv_buf.narrow(0, row_off, n_s * rec).view(n_s, rec)
            # NOTE: `.contiguous()` before each dtype view — field slices live at
            # arbitrary byte offsets inside the flat receive buffer, and wide-dtype
            # views require offset divisibility. (Repack cost is acceptable for the
            # correctness-first orchestration; see AGENTS.md §7.)
            recv_x.narrow(0, write_off, n_s).copy_(seg[:, :x_bytes].contiguous().view(x.dtype))
            recv_src_idx.narrow(0, write_off, n_s).copy_(seg[:, x_bytes:x_bytes + 4].contiguous().view(torch.int32).view(n_s))
            if has_topk:
                ti = x_bytes + 4
                recv_topk_idx.narrow(0, write_off, n_s).copy_(seg[:, ti:ti + num_topk * 8].contiguous().view(torch.int64))
                recv_topk_weights.narrow(0, write_off, n_s).copy_(seg[:, ti + num_topk * 8:ti + num_topk * 12].contiguous().view(torch.float32))
            if has_scales:
                si = x_bytes + 4 + num_topk * 12
                scales_seg = seg[:, si:si + num_scales * 4].contiguous().view(torch.float32)
                if recv_x_scales.dim() == 1:
                    scales_seg = scales_seg.view(n_s)
                recv_x_scales.narrow(0, write_off, n_s).copy_(scales_seg)
            write_off += n_s
            row_off += n_s * rec

        # --- 5. handle tensors (upstream-compatible shapes/semantics) ---
        # rank_prefix_matrix[src][dst] = inclusive prefix of tokens through
        # source src for destination dst (upstream [src][dst] orientation;
        # derivable from the all-gathered pairwise counts).
        rank_prefix_matrix = out_matrix.cumsum(dim=0).to(torch.int32).contiguous()  # [src, dst]
        num_channels = max(1, config.num_sms // 2)
        channel_prefix_matrix = torch.zeros((num_ranks, num_channels), dtype=torch.int32, device=x.device)
        recv_channel_prefix_matrix = torch.zeros((num_ranks, num_channels), dtype=torch.int32, device=x.device)

        # --- 6. event plumbing ---
        event = None
        if async_finish:
            event = EventHandle()  # captures current stream after enqueue

        return (recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights,
                num_recv_tokens_per_expert_list, rank_prefix_matrix, channel_prefix_matrix,
                recv_channel_prefix_matrix, recv_src_idx, send_head, event)

    def _orchestrated_combine(self, x, topk_weights, src_idx, rank_prefix_matrix,
                              channel_prefix_matrix, send_head, config, previous_event, async_finish):
        num_ranks = self.group_size
        rank = self.rank
        num_tokens, hidden = x.shape  # x = received rows [num_recv_tokens, hidden]
        has_topk_w = topk_weights is not None
        num_topk = topk_weights.shape[1] if has_topk_w else 0
        x_bytes = hidden * x.element_size()
        x_u8 = x.contiguous().view(torch.uint8)

        if previous_event is not None:
            previous_event.current_stream_wait()

        # --- row ranges per source rank ---
        # rank_prefix_matrix is [src][dst]; my incoming rows from source s end
        # at the inclusive prefix in column `rank`: rpm_me[s] = prefix through s.
        rpm_me = rank_prefix_matrix[:, rank].cpu().tolist()  # [R] inclusive prefixes
        row_bounds = [0] + rpm_me  # rows of source s: [row_bounds[s], row_bounds[s+1])

        # --- 1. group rows by source rank, pack segments ---
        # combine record: x_row | [topk_w row (4K)]
        rec2 = x_bytes + (num_topk * 4 if has_topk_w else 0)
        segments = []
        send_counts = []
        for s in range(num_ranks):
            start, end = row_bounds[s], row_bounds[s + 1]
            n_s = end - start
            send_counts.append(n_s * rec2)
            if n_s == 0:
                segments.append(torch.empty((0, rec2), dtype=torch.uint8, device=x.device))
                continue
            seg_x = x_u8.narrow(0, start, n_s)
            if has_topk_w:
                seg_w = topk_weights.narrow(0, start, n_s).contiguous().view(torch.uint8)
                segments.append(torch.cat([seg_x, seg_w], dim=1))
            else:
                segments.append(seg_x.contiguous())
        send_buf = torch.cat(segments, dim=0).view(-1)

        # --- 2. payload exchange back (transport strategy) ---
        # rows coming back from destination d = my tokens I dispatched to d
        my_toks_per_d = [(send_head[:, d] >= 0).nonzero(as_tuple=True)[0] for d in range(num_ranks)]
        recv_counts = [int(t.shape[0]) * rec2 for t in my_toks_per_d]
        total_recv_rows = sum(recv_counts) // rec2
        recv_buf = torch.empty(sum(recv_counts), dtype=torch.uint8, device=x.device)
        self.transport.all_to_all_bytes(send_buf, recv_buf, send_counts, recv_counts,
                                        stage_tag='combine.payload_exchange',
                                        blocking=not async_finish)

        # --- 3. per-original-token sum of returned copies ---
        combined_x = torch.zeros((send_head.shape[0], hidden), dtype=x.dtype, device=x.device)
        combined_w = None
        if has_topk_w:
            combined_w = torch.zeros((send_head.shape[0], num_topk), dtype=topk_weights.dtype, device=x.device)

        row_off = 0
        for d in range(num_ranks):
            n_d = recv_counts[d] // rec2
            if n_d == 0:
                continue
            seg = recv_buf.narrow(0, row_off, n_d * rec2).view(n_d, rec2)
            tok_ids = my_toks_per_d[d]  # ascending my-token ids sent to d
            combined_x.index_add_(0, tok_ids, seg[:, :x_bytes].contiguous().view(x.dtype))
            if has_topk_w:
                combined_w.index_add_(0, tok_ids, seg[:, x_bytes:x_bytes + num_topk * 4].contiguous().view(torch.float32))
            row_off += n_d * rec2

        event = None
        if async_finish:
            event = EventHandle()

        return combined_x, combined_w, event

    # noinspection PyTypeChecker
    def internode_dispatch(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                           handle: Optional[Tuple] = None,
                           num_tokens_per_rank: Optional[torch.Tensor] = None, num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
                           is_token_in_rank: Optional[torch.Tensor] = None, num_tokens_per_expert: Optional[torch.Tensor] = None,
                           topk_idx: Optional[torch.Tensor] = None, topk_weights: Optional[torch.Tensor] = None, expert_alignment: int = 1,
                           config: Optional[Config] = None,
                           previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                           allocate_on_comm_stream: bool = False) -> \
            Tuple[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor], Optional[torch.Tensor],
            Optional[torch.Tensor], List[int], Tuple, EventOverlap]:
        """
        Internode dispatch implementation, for more details, please refer to the `dispatch` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None

        # Launch the kernel with cached or non-cached mode
        x, x_scales = x if isinstance(x, tuple) else (x, None)
        if handle is not None:
            assert topk_idx is None and topk_weights is None
            is_token_in_rank, \
                rdma_channel_prefix_matrix, gbl_channel_prefix_matrix, \
                recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                recv_src_meta, send_rdma_head, send_nvl_head = handle
            num_recv_tokens = recv_src_meta.size(0)
            num_rdma_recv_tokens = send_nvl_head.size(0)
            recv_x, recv_x_scales, _, _, _, _, _, _, _, _, _, _, _, _, event = self.runtime.internode_dispatch(
                x, x_scales, topk_idx, topk_weights,
                None, None, is_token_in_rank, None,
                num_recv_tokens, num_rdma_recv_tokens,
                rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                expert_alignment, config, getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, None, None, None, None, EventOverlap(event)
        else:
            assert num_tokens_per_rank is not None and is_token_in_rank is not None and num_tokens_per_expert is not None
            recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, \
                rdma_channel_prefix_matrix, gbl_channel_prefix_matrix, \
                recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, \
                recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                recv_src_meta, send_rdma_head, send_nvl_head, event = self.runtime.internode_dispatch(
                x, x_scales, topk_idx, topk_weights,
                num_tokens_per_rank, num_tokens_per_rdma_rank, is_token_in_rank, num_tokens_per_expert,
                0, 0, None, None, None, None,
                expert_alignment, config, getattr(previous_event, 'event', None), async_finish, allocate_on_comm_stream)
            handle = (is_token_in_rank,
                      rdma_channel_prefix_matrix, gbl_channel_prefix_matrix,
                      recv_rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, recv_gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum,
                      recv_src_meta, send_rdma_head, send_nvl_head)
            return (recv_x, recv_x_scales) if x_scales is not None else recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, EventOverlap(event)

    # noinspection PyTypeChecker
    def internode_combine(self, x: torch.Tensor, handle: Union[tuple, list],
                          topk_weights: Optional[torch.Tensor] = None,
                          config: Optional[Config] = None,
                          previous_event: Optional[EventOverlap] = None, async_finish: bool = False,
                          allocate_on_comm_stream: bool = False) -> \
            Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Internode combine implementation, for more details, please refer to the `combine` docs.
        Normally, you should not directly call this function.
        """
        assert config is not None

        # Unpack handle
        is_combined_token_in_rank, \
            _, _, \
            rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix, gbl_rank_prefix_sum, \
            src_meta, send_rdma_head, send_nvl_head = handle

        # Launch the kernel
        combined_x, combined_topk_weights, event = self.runtime.internode_combine(
            x, topk_weights,
            src_meta, is_combined_token_in_rank,
            rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix,
            send_rdma_head, send_nvl_head, config, getattr(previous_event, 'event', None),
            async_finish, allocate_on_comm_stream)
        return combined_x, combined_topk_weights, EventOverlap(event)

    def clean_low_latency_buffer(self, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int) -> None:
        """
        As low-latency kernels require part of the buffer to be zero-initialized, so it is vital to clean the buffer
            if the buffer is dirty at some time.
        For example, after running the normal dispatch/combine, you must run this function before executing any
            low-latency kernel.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_experts: the number of all experts.
        """
        self.runtime.clean_low_latency_buffer(num_max_dispatch_tokens_per_rank, hidden, num_experts)

    # noinspection PyTypeChecker
    def low_latency_dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor,
                             num_max_dispatch_tokens_per_rank: int, num_experts: int,
                             async_finish: bool = False, return_recv_hook: bool = False) -> \
            Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple, EventOverlap, Callable]:
        """
        A low-latency implementation for dispatching with IBGDA **with implicit FP8 casting**.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Even for ranks in the same node, NVLink are fully disabled for simplicity.
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you can not hold more than 2
            low-latency kernels' result tensor at a single moment.

        Arguments:
            x: `torch.Tensor` with `torch.bfloat16`, shaped as `[num_tokens, hidden]`, only several hidden shapes are
                supported. The number of tokens to be dispatched must be less than `num_max_dispatch_tokens_per_rank`.
            topk_idx: `torch.Tensor` with `torch.int64`, shaped as `[num_tokens, num_topk]`, only several top-k shapes
                are supported. `-1` indices (not selecting any expert) are supported.
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch, all the ranks must hold the same value.
            num_experts: the number of all experts.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you not set this flag, the kernel will ensure the data's arrival.

        Returns:
            recv_x: a tuple with received tokens for each expert. The first element is a `torch.Tensor` shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.float8_e4m3fn`.
                The second tensor is the corresponding scales for the first element with shape
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 128]` with `torch.float`.
                Notice that, the last-two-dimension of the scaling tensors are in column-major for TMA compatibility.
                Moreover, not all tokens are valid, only some of the `num_max_dispatch_tokens_per_rank * num_ranks` are,
                as we do not synchronize CPU received count with GPU (also not incompatible with CUDA graph).
            recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens each
                expert receive. As mentioned before, all not tokens are valid in `recv_x`.
            handle: the communication handle to be used in the `low_latency_combine` function.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, event, hook = \
            self.runtime.low_latency_dispatch(x, topk_idx,
                                              num_max_dispatch_tokens_per_rank, num_experts,
                                              async_finish, return_recv_hook)
        handle = (packed_recv_src_info, packed_recv_layout_range, num_max_dispatch_tokens_per_rank, num_experts)
        tensors_to_record = (x, topk_idx,
                             packed_recv_x, packed_recv_x_scales, packed_recv_count,
                             packed_recv_src_info, packed_recv_layout_range)
        return (packed_recv_x, packed_recv_x_scales), packed_recv_count, handle, \
            EventOverlap(event, tensors_to_record if async_finish else None), hook

    # noinspection PyTypeChecker
    def low_latency_combine(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                            handle: tuple, async_finish: bool = False, return_recv_hook: bool = False) -> \
            Tuple[torch.Tensor, EventOverlap, Callable]:
        """
        A low-latency implementation for combining tokens (reduce **with weights**) with IBGDA.
        This kernel requires all the ranks (no matter intranode or internode) should be visible via RDMA
            (specifically, IBGDA must be enabled).
        Even for ranks in the same node, NVLink are fully disabled for simplicity.
        Warning: as there are only two buffers, and the returned tensors reuse the buffer, you can not hold more than 2
            low-latency kernels' result tensor at a single moment.

        Arguments:
            x: `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`,
                the local calculated tokens to be sent to this original rank and reduced.
            topk_idx: `[num_combined_tokens, num_topk]` with `torch.int64`, the expert indices selected by the dispatched
                tokens. `-1` indices (not selecting any expert) are supported. Note that, `num_combined_tokens` equals
                to the number of dispatched tokens.
            topk_weights: `[num_combined_tokens, num_topk]` with `torch.float`, the expert weights selected by the dispatched
                tokens. The received tokens will be reduced with the weights in this tensor.
            handle: the communication handle given by the `dispatch` function.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure the data's arrival.
                If you not set this flag, the kernel will ensure the data's arrival.

        Returns:
            combined_x: the reduced token tensor, with shape `[num_combined_tokens, num_topk]` and type `torch.bfloat16`.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        src_info, layout_range, num_max_dispatch_tokens_per_rank, num_experts = handle
        combined_x, event, hook = self.runtime.low_latency_combine(x, topk_idx, topk_weights, src_info, layout_range,
                                                                   num_max_dispatch_tokens_per_rank, num_experts,
                                                                   async_finish, return_recv_hook)
        tensors_to_record = (x, topk_idx, topk_weights, src_info, layout_range, combined_x)
        return combined_x, EventOverlap(event, tensors_to_record if async_finish else None), hook
