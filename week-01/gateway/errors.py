"""把供应商错误映射成网关自己的错误码，避免向调用方泄漏上游原始响应。"""


class GatewayError(Exception):
    """统一携带 HTTP 状态、业务错误码和重试策略，供服务层与 HTTP 层共同使用。"""

    def __init__(self, code, message, status=502, retryable=False, retry_after=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after

    def body(self, request_id):
        return {
            "error": {"code": self.code, "message": self.message, "retryable": self.retryable},
            "request_id": request_id,
        }


def provider_http_error(status, retry_after=None):
    # 上游 401/403 通常是网关持有的密钥有误，故对调用方映射为 502，且不重试。
    if status in (401, 403):
        return GatewayError("UPSTREAM_AUTH_ERROR", "上游鉴权失败，请检查服务端密钥。")
    if status == 429:
        return GatewayError("UPSTREAM_RATE_LIMITED", "上游模型限流。", 429, True, retry_after)
    if status in (408, 500, 502, 503, 504, 529):
        # 这些错误可能随时间恢复，交由服务层在次数和输出边界允许时退避重试。
        return GatewayError("UPSTREAM_UNAVAILABLE", "上游暂时不可用。", 503, True, retry_after)
    return GatewayError("UPSTREAM_BAD_REQUEST", "上游拒绝请求，请检查模型及协议配置。")


def protocol_error():
    return GatewayError("UPSTREAM_PROTOCOL_ERROR", "上游响应格式错误或流未正常结束。")
