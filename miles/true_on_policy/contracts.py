from __future__ import annotations

import math
from dataclasses import dataclass

from .schema import (
    QWEN3_DENSE_BLACKWELL_MXFP4_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_BLACKWELL_MXFP8_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_BLACKWELL_NVFP4_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_BLACKWELL_NVFP4_MIXED_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_MIXED_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_BLACKWELL_BF16_TRUE_ON_POLICY_V1_SCHEMA,
    QWEN3_DENSE_HOPPER_BF16_TRUE_ON_POLICY_V1_SCHEMA,
    KernelContract,
    LinearQuant,
    LogprobContract,
    ModelFamily,
    TrueOnPolicyContractName,
    TrueOnPolicyContractSchema,
)


@dataclass(frozen=True)
class TrueOnPolicyContract:
    """Internal parity contract selected by Miles and implemented by each backend."""

    schema: TrueOnPolicyContractSchema

    @property
    def name(self) -> TrueOnPolicyContractName:
        return self.schema.name

    @property
    def model_family(self) -> ModelFamily:
        return self.schema.model_family

    @property
    def required_kernel_contracts(self) -> tuple[KernelContract, ...]:
        return self.schema.required_kernel_contracts

    @property
    def logprob_contract(self) -> LogprobContract:
        return self.schema.logprob_contract

    @property
    def sglang_attention_backend(self) -> str:
        return self.schema.sglang_attention_backend

    @property
    def fsdp_attention_implementation(self) -> str:
        return self.schema.fsdp_attention_implementation

    @property
    def linear_quant(self) -> LinearQuant | None:
        return self.schema.linear_quant

    def linear_quant_of_layer(self, layer: int, num_layers: int) -> str | None:
        """The kernel format of decoder layer ``layer`` (0-based) of ``num_layers``."""
        tail = math.floor(num_layers * self.schema.linear_quant_tail_fraction + 0.5)  # nearest, halves up
        if self.schema.linear_quant_tail is not None and layer >= num_layers - tail:
            return self.schema.linear_quant_tail
        return self.kernel_format

    def describe_linear_quant(self, num_layers: int) -> str:
        """E.g. ``nvfp4: layers 0-29, mxfp8: layers 30-35``, for logs."""
        formats = [self.linear_quant_of_layer(i, num_layers) for i in range(num_layers)]
        runs, start = [], 0
        for i in range(1, num_layers + 1):
            if i == num_layers or formats[i] != formats[start]:
                runs.append(f"{formats[start]}: layers {start}-{i - 1}")
                start = i
        return ", ".join(runs)

    @property
    def kernel_format(self) -> str | None:
        """The linear format the kernels run (miles/kernels/quant/mx_linear.py LINEAR_FORMATS)."""
        return "nvfp4_4over6" if self.schema.four_over_six else self.linear_quant

    @property
    def disable_megatron_sequence_parallel(self) -> bool:
        return self.schema.disable_megatron_sequence_parallel

    def kernel_policy_kwargs_for(
        self,
        *,
        train_backend: str,
        sglang_target: str,
    ) -> dict[str, object]:
        uses_megatron = train_backend == "megatron"
        uses_tp_invariant_rollout = sglang_target == "fsdp_tp"
        return {
            "deterministic_inference": True,
            "deterministic_training": True,
            "sglang_attention_backend": self.sglang_attention_backend,
            "megatron_uses_sglang_backend": uses_megatron,
            "disable_rope_fusion": uses_megatron,
            "disable_bias_swiglu_fusion": uses_megatron,
            "batch_invariant_mode": uses_megatron,
            "tp_invariant_row_linear": uses_tp_invariant_rollout,
            "deterministic_tp_allreduce": uses_tp_invariant_rollout,
        }


QWEN3_DENSE_HOPPER_BF16_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_HOPPER_BF16_TRUE_ON_POLICY_V1_SCHEMA,
)


QWEN3_DENSE_BLACKWELL_BF16_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_BF16_TRUE_ON_POLICY_V1_SCHEMA,
)


QWEN3_DENSE_BLACKWELL_MXFP8_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_MXFP8_TRUE_ON_POLICY_V1_SCHEMA,
)
QWEN3_DENSE_BLACKWELL_MXFP4_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_MXFP4_TRUE_ON_POLICY_V1_SCHEMA,
)
QWEN3_DENSE_BLACKWELL_NVFP4_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_NVFP4_TRUE_ON_POLICY_V1_SCHEMA,
)
QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_TRUE_ON_POLICY_V1_SCHEMA,
)
QWEN3_DENSE_BLACKWELL_NVFP4_MIXED_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_NVFP4_MIXED_TRUE_ON_POLICY_V1_SCHEMA,
)
QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_MIXED_TRUE_ON_POLICY_V1 = TrueOnPolicyContract(
    schema=QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_MIXED_TRUE_ON_POLICY_V1_SCHEMA,
)


_CONTRACT_BY_NAME = {
    contract.name: contract
    for contract in (
        QWEN3_DENSE_HOPPER_BF16_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_BF16_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_MXFP8_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_MXFP4_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_NVFP4_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_NVFP4_MIXED_TRUE_ON_POLICY_V1,
        QWEN3_DENSE_BLACKWELL_NVFP4_4OVER6_MIXED_TRUE_ON_POLICY_V1,
    )
}


def get_true_on_policy_contract(name: str) -> TrueOnPolicyContract:
    try:
        return _CONTRACT_BY_NAME[name]
    except KeyError as exc:
        supported = ", ".join(sorted(_CONTRACT_BY_NAME))
        raise ValueError(f"Unsupported true-on-policy contract {name!r}. Supported contracts: {supported}") from exc


def all_true_on_policy_contracts() -> tuple[TrueOnPolicyContract, ...]:
    return tuple(_CONTRACT_BY_NAME.values())
