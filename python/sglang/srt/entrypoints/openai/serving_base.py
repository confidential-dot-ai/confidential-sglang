from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    List,
    Optional,
    Tuple,
    Union,
)

import meteorjson
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from sglang.srt.constants import ROUTING_KEY_HEADER
from sglang.srt.entrypoints.openai.encoding_dsv32 import DS32EncodingError
from sglang.srt.entrypoints.openai.protocol import ErrorResponse, OpenAIServingRequest
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.observability.req_time_stats import monotonic_time
from sglang.srt.runtime_context import get_observability, get_serving, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dfly_validation import resolve_hy4_dfly_sampling_defaults
from sglang.srt.utils.json_response import ORJSONResponse

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

SSE_KEEPALIVE = ": keep-alive\n\n"


async def prefetch_first_chunk(
    generator: AsyncGenerator[Any, None],
    wait_s: float,
    validated: Optional[asyncio.Event] = None,
    validated_wait_s: float = 0,
) -> asyncio.Task:
    """confidential-sglang: start a stream and wait for its first chunk, at most
    ``wait_s`` seconds (forever when ``wait_s`` <= 0). The returned task is done
    when the chunk (or the validation error) came in time; otherwise the caller
    streams keep-alives with KeepaliveStreamingResponse while it finishes.

    With ``validated`` (set by the tokenizer manager after tokenization and
    validation), the ``wait_s`` clock starts only then: a prompt over the
    context length still gets HTTP 400, however long its tokenization takes.
    That first wait also covers a remote media fetch and the pause gate of a
    weight update, so it stops after ``validated_wait_s`` (no limit when <= 0)
    and the stream goes on as without ``validated``. A caller that passes a
    positive ``wait_s`` without ``validated`` gets the old behavior: HTTP 200
    after ``wait_s`` even while the request is still in tokenization.

    The first chunk only comes with the first output token, so a long prompt
    held the connection silent for the whole prefill: 37 s for 870K tokens on
    4x B200 DeepSeek-V4.1, with not even the HTTP headers sent."""
    first = asyncio.ensure_future(generator.__anext__())
    try:
        if validated is not None:
            gate = asyncio.ensure_future(validated.wait())
            try:
                await asyncio.wait(
                    {first, gate},
                    timeout=validated_wait_s if validated_wait_s > 0 else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                gate.cancel()
        if not first.done():
            await asyncio.wait({first}, timeout=wait_s if wait_s > 0 else None)
    except BaseException:
        first.cancel()
        raise
    return first


def validation_event(request: Any) -> asyncio.Event:
    """confidential-sglang: the event the tokenizer manager sets once
    ``request`` passed tokenization and validation (prefetch_first_chunk)."""
    event = asyncio.Event()
    request.validated_event = event
    return event


class KeepaliveStreamingResponse(StreamingResponse):
    """confidential-sglang: the body of a stream whose first chunk is late. Sends
    an SSE comment every ``interval_s`` until the chunk lands, then the stream.
    A validation error raised by then goes in-stream, as a later error would.
    Owns the pending first-chunk task and the generator however streaming ends
    (client gone, send failure), so the request is never left running."""

    def __init__(
        self,
        first: asyncio.Task,
        generator: AsyncGenerator[Any, None],
        *,
        interval_s: float,
        error_chunk: Callable[[str], str],
        **kwargs,
    ):
        self._first = first
        self._generator = generator
        self._interval_s = interval_s if interval_s > 0 else 10.0
        self._error_chunk = error_chunk
        super().__init__(self._body(), **kwargs)

    async def _body(self):
        try:
            # Body bytes with the headers: some proxies time out on body silence.
            yield SSE_KEEPALIVE
            while not self._first.done():
                done, _ = await asyncio.wait({self._first}, timeout=self._interval_s)
                if not done:
                    yield SSE_KEEPALIVE
            try:
                chunk = self._first.result()
            except StopAsyncIteration:
                return
            except ValueError as e:
                yield f"data: {self._error_chunk(str(e))}\n\n"
                yield "data: [DONE]\n\n"
                return
            yield chunk
            async for chunk in self._generator:
                yield chunk
        finally:
            await self._close()

    async def _close(self):
        if not self._first.done():
            self._first.cancel()
        # The generator is running inside the task until it settles; closing it
        # before then raises "asynchronous generator is already running".
        await asyncio.wait({self._first})
        if not self._first.cancelled():
            self._first.exception()  # retrieved, so asyncio does not log it
        await self._generator.aclose()

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self.body_iterator.aclose()

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # The body may never have started (header send failed).
            await self.body_iterator.aclose()
            await self._close()


def request_chat_template_error(
    chat_template_kwargs: Optional[dict],
    default_chat_template_kwargs: Optional[dict],
) -> Optional[str]:
    """Why a request's ``chat_template_kwargs`` may not be rendered, or None.

    ``apply_chat_template`` compiles a ``chat_template`` kwarg in place of the
    server's template, so a request may carry the key only when the server runs
    with --trust-request-chat-template, or with the value
    --default-chat-template-kwargs sets: the server merges that value into
    requests itself, and it renders nothing new. Every route that merges
    request kwargs into render kwargs calls this first.
    """
    if not chat_template_kwargs or "chat_template" not in chat_template_kwargs:
        return None
    defaults = default_chat_template_kwargs or {}
    if (
        "chat_template" in defaults
        and chat_template_kwargs["chat_template"] == defaults["chat_template"]
    ):
        return None
    if get_serving().trust_request_chat_template:
        return None
    return (
        "Request-supplied chat_template is not allowed. Start the server "
        "with --trust-request-chat-template to permit it."
    )


# Base class for specific endpoint handlers
class OpenAIServingBase(ABC):
    """Abstract base class for OpenAI endpoint handlers"""

    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager
        self.allowed_custom_labels = (
            set(get_observability().tokenizer_metrics_allowed_custom_labels)
            if isinstance(self.tokenizer_manager.server_args, ServerArgs)
            and get_observability().tokenizer_metrics_allowed_custom_labels
            else None
        )

    def _resolve_speculative_sampling_defaults(self, request, sampling_params):
        if get_spec().speculative_algorithm != "DFLY":
            return sampling_params
        return resolve_hy4_dfly_sampling_defaults(
            sampling_params,
            request_sampling=request.model_dump(
                include={"temperature", "top_k", "top_p", "min_p"},
                exclude_unset=True,
            ),
            architectures=self.tokenizer_manager.model_config.hf_config.architectures,
        )

    def _parse_model_parameter(self, model: str) -> Tuple[str, Optional[str]]:
        """Parse 'base-model:adapter-name' syntax to extract LoRA adapter.

        Returns (base_model, adapter_name), preserving an exact served model
        name even when it contains colons (e.g. an object-storage URI).
        """
        if ":" not in model:
            return model, None

        served_model_name = self.tokenizer_manager.served_model_name
        if model == served_model_name:
            return model, None

        # Match the full served name before splitting URI schemes like s3://.
        if model.startswith(f"{served_model_name}:"):
            base_model = served_model_name
            adapter_name = model[len(served_model_name) + 1 :]
        else:
            base_model, adapter_name = model.split(":", 1)

        return base_model.strip(), adapter_name.strip() or None

    def _validate_model_name(self, model: Optional[str]) -> Optional[str]:
        """Reject a `model` this server does not serve.

        Without this a typo'd or misrouted model name is served normally and
        echoed back in the response, so a client that fails over to the wrong
        deployment gets plausible output from the wrong model with no signal.
        `/v1/models/{model}` already 404s on an unknown name; this applies the
        same rule to the inference path.

        Accepts the served name, the underlying model path, and any loaded
        LoRA adapter, including through the `base-model:adapter` syntax.
        Returns an error string, or None when the name is acceptable.
        """
        if not model or not model.strip():
            # `model` has always been optional here, and tightening that is a
            # separate decision from rejecting a name that is simply wrong.
            return None

        base_model, _adapter = self._parse_model_parameter(model.strip())
        tm = self.tokenizer_manager

        allowed = {
            getattr(tm, "served_model_name", None),
            getattr(tm, "model_path", None),
        }
        if getattr(tm.server_args, "enable_lora", False):
            try:
                allowed |= {
                    ref.lora_name
                    for ref in tm.lora_registry.get_all_adapters().values()
                }
            except Exception:
                # A registry we cannot read is our fault, not the caller's.
                # Never turn an internal fault into a 400 on a valid request.
                return None
        allowed.discard(None)

        if base_model in allowed:
            return None
        return f"The model `{base_model}` does not exist."

    def _resolve_lora_path(
        self,
        request_model: str,
        explicit_lora_path: Optional[Union[str, List[Optional[str]]]],
    ) -> Optional[Union[str, List[Optional[str]]]]:
        """Resolve LoRA adapter with priority: model parameter > explicit lora_path.

        Returns adapter name or None. Supports both single values and lists (batches).
        """
        _, adapter_from_model = self._parse_model_parameter(request_model)

        # Model parameter adapter takes precedence
        if adapter_from_model is not None:
            return adapter_from_model

        # Fall back to explicit lora_path
        return explicit_lora_path

    async def handle_request(
        self, request: OpenAIServingRequest, raw_request: Request
    ) -> Union[Any, StreamingResponse, ErrorResponse]:
        """Handle the specific request type with common pattern
        If you want to override this method, you should be careful to record the validation time.
        """
        received_time = monotonic_time()

        try:
            # Validate request
            error_msg = self._validate_request(request)
            if error_msg:
                return self.create_error_response(error_msg)

            # Log the raw OpenAI request payload before conversion to tokenized form.
            request_logger = self.tokenizer_manager.request_logger
            if request_logger.log_requests and request_logger.log_requests_level >= 2:
                request_logger.log_openai_received_request(request, request=raw_request)

            # Convert off-loop: jinja render + full-prompt tokenization blocks
            # the loop on long prompts, and the rust tokenizer releases the GIL.
            loop = asyncio.get_running_loop()
            adapted_request, processed_request = await loop.run_in_executor(
                None, self._convert_to_internal_request, request, raw_request
            )

            if isinstance(adapted_request, (GenerateReqInput, EmbeddingReqInput)):
                # Only set timing fields if adapted_request supports them
                adapted_request.received_time = received_time

            # Note(Xinyuan): raw_request below is only used for detecting the connection of the client
            if hasattr(request, "stream") and request.stream:
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
        except HTTPException as e:
            return self.create_error_response(
                message=e.detail, err_type=str(e.status_code), status_code=e.status_code
            )
        except ValueError as e:
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except DS32EncodingError as e:
            logger.info(f"DS32EncodingError: {e}")
            return self.create_error_response(
                message=str(e),
                err_type="BadRequest",
                status_code=400,
            )
        except Exception as e:
            logger.exception(f"Error in request: {e}")
            return self.create_error_response(
                message=f"Internal server error: {str(e)}",
                err_type="InternalServerError",
                status_code=500,
            )

    @abstractmethod
    def _request_id_prefix(self) -> str:
        """Generate request ID based on request type"""
        pass

    @abstractmethod
    def _convert_to_internal_request(
        self,
        request: OpenAIServingRequest,
        raw_request: Request = None,
    ) -> tuple[GenerateReqInput, OpenAIServingRequest]:
        """Convert OpenAI request to internal format"""
        pass

    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[StreamingResponse, ErrorResponse, ORJSONResponse]:
        """Handle streaming request

        Override this method in child classes that support streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    async def _handle_non_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: OpenAIServingRequest,
        raw_request: Request,
    ) -> Union[Any, ErrorResponse, ORJSONResponse]:
        """Handle non-streaming request

        Override this method in child classes that support non-streaming requests.
        """
        return self.create_error_response(
            message=f"{self.__class__.__name__} does not support non-streaming requests",
            err_type="NotImplementedError",
            status_code=501,
        )

    def _validate_request(self, _: OpenAIServingRequest) -> Optional[str]:
        """Validate request"""
        pass

    def _top_logprobs_error(self, field: str, value: Optional[int]) -> Optional[str]:
        vocab_size = self.tokenizer_manager.model_config.vocab_size
        if value is not None and not 0 <= value <= vocab_size:
            return f"{field} must be in [0, {vocab_size}], got {value}."
        return None

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """Create an error response"""
        # TODO: remove fastapi dependency in openai and move response handling to the entrypoint
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return ORJSONResponse(content=error.model_dump(), status_code=status_code)

    def error_response_for_first_chunk(self, chunk: Any) -> Optional[ORJSONResponse]:
        """confidential-sglang: a stream whose first chunk is an error event was
        refused before any output (an admission abort, such as DSpark refusing
        min_p or logprobs). Answer it with the error's status, as the
        non-streaming request gets, instead of HTTP 200 and an SSE error
        event. Measured through the PD router on DeepSeek-V4.1 (dsv41-262k):
        non-streaming 400, streaming 200 + `data: {"error": ...}`."""
        if not isinstance(chunk, str) or not chunk.startswith('data: {"error"'):
            return None
        try:
            error = json.loads(chunk[len("data: "):])["error"]
            code = int(error["code"])
        except (ValueError, KeyError, TypeError):
            return None
        if not 400 <= code < 600:
            return None
        return self.create_error_response(
            str(error.get("message", "")), str(error.get("type", "BadRequestError")), code
        )

    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
    ) -> str:
        """Create a streaming error response"""
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=None,
            code=status_code,
        )
        return json.dumps({"error": error.model_dump()})

    def extract_custom_labels(self, raw_request):
        if (
            not self.allowed_custom_labels
            or not get_observability().tokenizer_metrics_custom_labels_header
        ):
            return None

        custom_labels = None
        header = get_observability().tokenizer_metrics_custom_labels_header
        try:
            raw_labels = (
                meteorjson.loads(raw_request.headers.get(header))
                if raw_request and raw_request.headers.get(header)
                else None
            )
        except json.JSONDecodeError as e:
            logger.exception(f"Error in request: {e}")
            raw_labels = None

        if isinstance(raw_labels, dict):
            custom_labels = {
                label: value
                for label, value in raw_labels.items()
                if label in self.allowed_custom_labels
            }
        return custom_labels

    def extract_routing_key(self, raw_request):
        if raw_request is None:
            return None
        return raw_request.headers.get(ROUTING_KEY_HEADER)

    def extract_routed_dp_rank_from_header(
        self, raw_request: Request, body_routed_dp_rank: Optional[int] = None
    ) -> Optional[int]:
        """Extract routed_dp_rank from HTTP header, with higher priority than routed_dp_rank in body.

        Header name: X-Data-Parallel-Rank (case-insensitive in HTTP/1.1/2)
        """
        if raw_request is None:
            return body_routed_dp_rank

        header_value = raw_request.headers.get("x-data-parallel-rank")
        if header_value is not None:
            try:
                header_dp_rank = int(header_value)
                if (
                    body_routed_dp_rank is not None
                    and header_dp_rank != body_routed_dp_rank
                ):
                    logger.debug(
                        f"X-Data-Parallel-Rank header ({header_dp_rank}) overrides "
                        f"body routed_dp_rank ({body_routed_dp_rank})"
                    )
                return header_dp_rank
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid X-Data-Parallel-Rank header: must be an integer, got '{header_value}'",
                )

        return body_routed_dp_rank
