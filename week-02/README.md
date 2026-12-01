# 第二章作业：工具治理与模拟转账

`tool_governance_demo.py` 已完成任务 1–6，保留原练习副本 `tool_governance_demo-无答案.py` 方便对照。

## 安装与验收

在 `AI-Agent-Training/week-02` 目录使用 Python 3.12+：

```bash
uv sync --frozen
uv run python -m pytest tests/test_tool_governance.py -v -k "transfer"
uv run python tool_governance_demo.py
```

也可以在已有环境安装 `pydantic>=2.7,<3` 和 `pytest>=8,<10` 后，直接执行题目要求的 `python -m pytest tests/test_tool_governance.py -v -k "transfer"`。

五项验收分别覆盖参数校验、业务预检、权限与模式、一次性审批及成功转账、超时处理。全部通过 runtime.invoke 调用工具，原测试只移动至 tests 目录，未修改断言。验收与演示均使用内存模拟账户，不需要 API 密钥。

`uv run python -m pytest -v` 会运行全部 10 个用例，额外验证教学区间边界，以及转入账户不存在/属于其他租户时不扣款。

## 对照源码理解

| 任务 | 实现 | 关键点 |
|---|---|---|
| 1 | ACCOUNTS | 以 `(tenant_id, account_id)` 为键，余额为 float |
| 2 | TransferArgs | 继承 StrictArgs，保留 extra="forbid"，只允许三个业务字段 |
| 3 | transfer_precheck | 先检查教学金额区间，再检查当前租户余额；不扣款 |
| 4 | transfer_handler | 大额请求先等待；转入账户存在才修改双方余额 |
| 5 | build_tools | 高风险写操作、需审批、2 秒超时、非幂等、零重试 |
| 6 | _redact | 在统一输出出口将账号转换为 ACC-A-****3456 |

50000 < amount <= 80000 是教学拦截区间。50000 可以继续，80000 被拦截；90000 通过余额检查和审批后进入 sleep(3.0)，由 2 秒执行超时提前取消。因为等待放在扣款之前，该场景双方余额不变。框架仍返回 TIMEOUT_UNKNOWN，避免将非幂等写操作的超时当成可安全重试。

权限判断先检查规则、Plan 模式、白名单与业务权限，再进入预检和审批。审批与用户、租户、工具及完整参数绑定，成功消费后不能复用；canonical_target 用于权限规则的目标匹配。PermissionEngine.decide 保持原样。

## 演示输出

原有订单、退款、Shell 治理演示之后，新增两次经过 runtime.invoke 的转账请求：

- 未审批：`action="confirm"`，`code="APPROVAL_REQUIRED"`，余额不变。
- 审批后：`code="OK"`，`txn_id="000003"`，转出账号 `ACC-A-****3456`，转入账号 `ACC-A-****4321`。

演示最后逐条打印审计记录。框架审计只记录 trace_id、调用标识、身份、租户、阶段、错误码、参数名和耗时，不保存原始账号或金额正文；脱敏账号显示在相邻的工具返回结果中。

已保存的验证证据：`evidence/tests.xml` 为全部 10 个测试的 JUnit 报告，`evidence/demo.jsonl` 为离线演示输出，包含 CONFIRM、脱敏后的转账结果和逐条审计记录。

示例初始余额 100000.0 / 5000.0，转账 1200.0 后为 98800.0 / 6200.0。数据仅在当前 Python 进程内修改，测试夹具在每个用例结束后恢复账户快照。
