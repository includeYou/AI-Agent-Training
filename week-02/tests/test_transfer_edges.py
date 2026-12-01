"""补充边界验证：仍全部通过 runtime.invoke，不直接调用 handler。"""

import asyncio

import pytest

import tool_governance_demo as demo


def context(**overrides):
    return demo.base_context(
        permissions=frozenset({"transfer:execute"}),
        allowed_tools=frozenset({"transfer"}),
        **overrides,
    )


@pytest.mark.parametrize("target", ["ACC-A-999999", "ACC-B-111111"])
def test_transfer_missing_or_other_tenant_destination_never_debits(target):
    async def exercise():
        snapshot = demo.ACCOUNTS.copy()
        runtime, approvals, audit = demo.build_runtime()
        args = {"from_account": "ACC-A-123456", "to_account": target, "amount": 100.0}
        approvals.approve("edge_approval", context(), "transfer", args)
        result = await runtime.invoke(
            demo.ToolCall("call_missing", "transfer", args),
            context(approval_id="edge_approval"),
        )
        assert result.code == "ACCOUNT_NOT_FOUND"
        assert demo.ACCOUNTS == snapshot
        assert audit.records[-1].code == "ACCOUNT_NOT_FOUND"

    asyncio.run(exercise())


@pytest.mark.parametrize("amount,code", [
    (50_000.0, "APPROVAL_REQUIRED"),
    (80_000.0, "EXCEED_LIMIT"),
    (80_000.01, "APPROVAL_REQUIRED"),
])
def test_transfer_precheck_interval_boundaries_without_side_effects(amount, code):
    async def exercise():
        snapshot = demo.ACCOUNTS.copy()
        runtime, _, _ = demo.build_runtime()
        result = await runtime.invoke(
            demo.ToolCall("call_boundary", "transfer", {
                "from_account": "ACC-A-123456", "to_account": "ACC-A-654321", "amount": amount
            }),
            context(),
        )
        assert result.code == code
        assert demo.ACCOUNTS == snapshot

    asyncio.run(exercise())
