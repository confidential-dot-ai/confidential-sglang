#!/usr/bin/env python3
"""Build-time inline-only policy for request-supplied media in the pinned SGLang worker.

Media is accepted only as bytes, a data: URL or raw base64. The URL download
and local-file branches are replaced, not guarded, and Pillow opens only
IMAGE_FORMATS. FFmpeg-backed decoders receive only bytes that start with a
known binary container and carry no playlist or manifest marker, so FFmpeg
never selects a demuxer that opens nested URLs or files. Source hashes make
upstream changes require another review.
"""
import argparse
import ast
import hashlib
from pathlib import Path

IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "GIF")

SOURCE_HASHES = {
    "srt/multimodal/media_io.py": "a6381fdd22e9fe3590db5568a6c02cdf308d6bb21e71d6c5ed6e02865a64ed98",
    "srt/utils/video_decoder.py": "e3faa20fdb79fab97a27346fba273b96a02d87198c3105dbeb376d1a54ecf909",
    "srt/multimodal/cache/identity.py": "2210bf5df04cbd2763a795cc676c2d30e13ff3652591d5845fbbce1f1f662d93",
    "srt/multimodal/processors/mimo_v2.py":
        "2a77c09cbe079c1ddaa8e4547e0e15ba42a9c0bad069bf69db7e57a2901c534a",
    "srt/multimodal/processors/mimo_audio.py":
        "a5b82934dd6d1e37aae71c85d533107cdd05bd6a4dd8486bf483bcbc4a86b281",
    "srt/multimodal/processors/moss_vl.py":
        "b6a1449e2c8ee12d98288b061600d49b3b00a242e93036e7a44ad032de2e6e91",
    "srt/multimodal/processors/inkling.py":
        "b1dc705d653be39c85feac3a8aa2590124338e518b889f775c2c4eef870b6069",
    "srt/multimodal/inkling/image_processing.py":
        "b7146ff5667b4ca61684c48e54c75ee4436ce75086b49c2c15868dfb77bb264f",
    "srt/multimodal/inkling/feature_extraction.py":
        "51bd74ba735aeb493be8f66eb917c69c1b3c10c8a16a021bb37aec7a9ce7ea74",
    "srt/multimodal/audio_from_video.py": "5adc7bbb670090b364c4ad9437a15eb4ff39dbaf4061e83326daea95cf237f15",
    "srt/multimodal/processors/transformers_auto.py":
        "af4fec22d171362b3aae97089af4f5d93c1699f6c7fc98d71a29083c0cc38371",
    "srt/multimodal/processors/bailing_mm.py":
        "c1fa80e0c093b14ab7094bf58e0db85cb463858bc0fca44729a9384f2965af70",
    "srt/multimodal/processors/dots_note_omni_video_core/preprocess.py":
        "63c70d1cf7ea1e73a1070934c01a07bc59898dcbf1a2c49554b4273747336143",
    "srt/multimodal/inkling2/image_processing.py":
        "98840bba1aa282dca28063e4ed206656323fb542ede5bf7f01a4df0c863b0a3b",
    "srt/multimodal/inkling2/processor.py":
        "82fc470b656addb5baa313bbac970da944b93421067cd5a7ff856dc1d2124a25",
}

INLINE_ONLY = "Media URLs and paths are not supported; send media inline as a data: URL or base64"

# Whole definitions replaced by qualified name.
DEFINITIONS = {
    "srt/multimodal/media_io.py": {
        # Upstream #51738 checks client URLs here (validate_remote_media_url and
        # every redirect of open_remote_media call it).
        "check_remote_media_url": f'''\
def check_remote_media_url(url: str) -> str:
    raise ValueError({INLINE_ONLY!r})
''',
        "download_remote_media": f'''\
def download_remote_media(url: str, timeout: float) -> bytes:
    raise ValueError({INLINE_ONLY!r})
''',
        "get_mm_http_session": f'''\
def get_mm_http_session() -> requests.Session:
    raise ValueError({INLINE_ONLY!r})
''',
        # Upstream's remote fetch and its local-file allowlist (#51738): no URL is
        # fetched and no caller-named path is opened, whatever the server flags.
        "open_remote_media": f'''\
@contextmanager
def open_remote_media(url: str, timeout: float):
    raise ValueError({INLINE_ONLY!r})
    yield
''',
        "_open_local_media_file": f'''\
def _open_local_media_file(path: str) -> BinaryIO:
    raise ValueError({INLINE_ONLY!r})
''',
        "check_local_media_file": f'''\
def check_local_media_file(path: str) -> str:
    raise ValueError({INLINE_ONLY!r})
''',
        "local_media_decoder_source": f'''\
def local_media_decoder_source(path: str) -> Union[str, bytes]:
    raise ValueError({INLINE_ONLY!r})
''',
        "read_local_media_file": f'''\
def read_local_media_file(path: str) -> bytes:
    raise ValueError({INLINE_ONLY!r})
''',
        "is_local_media_path": '''\
def is_local_media_path(value: str) -> bool:
    return False
''',
        "load_image": '''\
def load_image(
    image_file: Union[Image.Image, str, ImageData, bytes],
    gpu_image_decode: GPUImageDecodeMode = True,
    apply_exif_orientation: bool = True,
) -> tuple[Union[torch.Tensor, Image.Image], Optional[tuple[int, int]]]:
    """Load an image given as ImageData, a PIL Image, bytes, a data: URL or base64."""
    if isinstance(image_file, ImageData):
        image_file = image_file.url
    if isinstance(image_file, Image.Image):
        image = _fully_load_pil_image(image_file)
        if apply_exif_orientation:
            image = _apply_exif_orientation(image)
        return image, (image.width, image.height)
    if isinstance(image_file, (bytes, str)):
        if isinstance(image_file, bytes):
            charge_media_buffer(image_file)
        image_bytes = inline_media_bytes(image_file)
        image = _load_image(
            image_bytes=image_bytes,
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
        )
        return image, None
    raise ValueError(f"Invalid image: {image_file}")
''',
        "get_image_bytes": f'''\
import re

IMAGE_FORMATS = {IMAGE_FORMATS!r}
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")


def inline_media_bytes(media: Union[str, bytes]) -> bytes:
    """Decode media given inline as bytes, a data: URL or raw base64.

    Any other string, such as a URL or a path, raises ValueError without
    network or filesystem access.
    """
    if isinstance(media, (bytes, bytearray, memoryview)):
        return bytes(media)
    if not isinstance(media, str):
        raise ValueError(f"Unsupported media input type: {{type(media).__name__}}")
    if media.startswith("data:"):
        _, separator, encoded = media.partition(",")
        if not separator:
            raise ValueError("Invalid media data URL")
        charge_base64(encoded)
        return pybase64.b64decode(encoded, validate=True)
    if _URL_SCHEME.match(media):
        raise ValueError({INLINE_ONLY!r})
    charge_base64(media)
    try:
        return pybase64.b64decode(media, validate=True)
    except ValueError as error:
        raise ValueError(f"{INLINE_ONLY}: {{error}}") from error


_MEDIA_CONTAINER = re.compile(
    rb"RIFF....(?:WAVE|AVI )|....ftyp|\\x1a\\x45\\xdf\\xa3|fLaC|OggS|ID3|\\xff[\\xe0-\\xff]|#!AMR",
    re.DOTALL,
)
# Markers of FFmpeg demuxers that open nested URLs or files; DASH and IMF probe the whole buffer.
_MEDIA_MANIFEST = re.compile(
    rb"<mpd|<compositionplaylist|#extm3u|ffconcat version|c=in ip", re.IGNORECASE
)


def inline_media_container(media: Union[str, bytes]) -> bytes:
    """Decode inline audio or video for FFmpeg; refuse any other container."""
    data = inline_media_bytes(media)
    if not _MEDIA_CONTAINER.match(data) or _MEDIA_MANIFEST.search(data):
        raise ValueError("Unsupported audio or video container")
    return data


def get_image_bytes(image_file: Union[str, bytes]) -> bytes:
    """Normalize an inline image input into raw bytes."""
    if isinstance(image_file, bytes):
        charge_media_buffer(image_file)
    return inline_media_bytes(image_file)


def _open_allowed_image(fp, mode="r", formats=None):
    allowed = [name for name in formats or IMAGE_FORMATS if name.upper() in IMAGE_FORMATS]
    return _open_any_image(fp, mode, allowed)


# Every Image.open in the worker, including model-specific processors.
_open_any_image = Image.open
Image.open = _open_allowed_image
''',
        "_normalize_video_input": '''\
def _normalize_video_input(
    video_file: Union[str, bytes], *, read_local_bytes: bool = False
) -> bytes:
    """Decode an inline video input to bytes."""
    if isinstance(video_file, bytes):
        charge_media_buffer(video_file)
    return inline_media_bytes(video_file)
''',
        "get_video_bytes": '''\
def get_video_bytes(video_file: Union[str, bytes, VideoData]) -> bytes:
    """Decode an inline video input to its encoded bytes."""
    if isinstance(video_file, VideoData):
        video_file = video_file.url
    if isinstance(video_file, bytes):
        charge_media_buffer(video_file)
    return inline_media_bytes(video_file)
''',
    },
    "srt/multimodal/processors/bailing_mm.py": {
        "BailingMMMultimodalProcessor._request_url": f'''\
    @staticmethod
    def _request_url(item, decode=inline_media_bytes, media_type="image/png"):
        import base64

        if isinstance(item, (ImageData, VideoData)):
            item = item.url
        elif isinstance(item, dict):
            if "url" not in item:
                raise ValueError("Bailing media dictionaries must contain a url")
            item = item["url"]
        if not isinstance(item, str) or not item.startswith("data:"):
            raise ValueError({INLINE_ONLY!r})
        # The model's processor parses this again; hand it only the checked bytes.
        return f"data:{{media_type}};base64,{{base64.b64encode(decode(item)).decode()}}"
''',
    },
    "srt/multimodal/processors/moss_vl.py": {
        "MossVLImageProcessor._normalize_video_string": '''\
    def _normalize_video_string(self, value: str) -> Tuple[str, Optional[str]]:
        temp_path = self._write_video_bytes_to_tempfile(inline_media_container(value))
        return temp_path, temp_path
''',
    },
    "srt/multimodal/inkling2/image_processing.py": {
        "_load_image_bytes": f'''\
def _load_image_bytes(image: bytes | str | os.PathLike | Image.Image) -> bytes:
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    if isinstance(image, Image.Image):
        buffer = io.BytesIO()
        mode = "RGBA" if image.has_transparency_data else "RGB"
        with image.convert(mode) as pixels:
            pixels.save(buffer, format="PNG")
        return buffer.getvalue()
    if isinstance(image, str):
        from sglang.srt.multimodal.media_io import inline_media_bytes

        return inline_media_bytes(image)
    raise ValueError({INLINE_ONLY!r})
''',
    },
    "srt/multimodal/inkling2/processor.py": {
        "_resolve_image": '''\
def _resolve_image(image):
    if isinstance(image, Mapping):
        image = image["url"]
    elif isinstance(image, ImageData):
        image = image.url
    return image
''',
    },
    "srt/multimodal/cache/identity.py": {
        "_read_media_bytes": '''\
def _read_media_bytes(media: str | bytes) -> bytes:
    from sglang.srt.multimodal.media_io import inline_media_bytes

    return inline_media_bytes(media)
''',
    },
}

# Exact (old, new) text edits; each old text occurs once in the pinned source.
TEXT_EDITS = {
    "srt/multimodal/media_io.py": [
        ("        image = Image.open(BytesIO(image_bytes))\n",
         "        image = Image.open(BytesIO(image_bytes), formats=IMAGE_FORMATS)\n"),
        ('''\
    # Normalize input: resolve URL / base64 / file:// to bytes or path
    if isinstance(audio_file, bytes):
        charge_media_buffer(audio_file)
        source = audio_file
    elif isinstance(audio_file, str) and audio_file.startswith("data:"):
        source = _decode_bare_base64(audio_file.split(",", 1)[1])
    elif isinstance(audio_file, str) and (
        audio_file.startswith("http://") or audio_file.startswith("https://")
    ):
        timeout = media_url_timeout(5)
        source = download_remote_media(audio_file, timeout=timeout)
    elif isinstance(audio_file, str) and audio_file.startswith("file://"):
        source = local_media_decoder_source(unquote(urlparse(audio_file).path))
    elif isinstance(audio_file, str):
        source = local_media_decoder_source(audio_file)
    else:
        raise ValueError(f"Invalid audio format: {audio_file}")
''', """\
    if isinstance(audio_file, bytes):
        charge_media_buffer(audio_file)
    source = inline_media_container(audio_file)
"""),
        ('''\
    if isinstance(source, bytes):
        header = source[:16]
    else:
        with open(source, "rb") as audio_stream:
            header = audio_stream.read(16)
''', "    header = source[:16]\n"),
    ],
    "srt/utils/video_decoder.py": [
        ('''\
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            from sglang.srt.multimodal.media_io import get_video_bytes

            source = get_video_bytes(source)
        self._source = source
        self._num_decode_threads = num_decode_threads
''', f'''\
        from sglang.srt.multimodal.media_io import inline_media_container

        if not isinstance(source, bytes):
            raise ValueError({INLINE_ONLY!r})
        source = inline_media_container(source)
        self._source = source
        self._num_decode_threads = num_decode_threads
'''),
    ],
    "srt/multimodal/processors/mimo_v2.py": [
        ("    download_remote_media,\n    local_media_decoder_source,\n    media_url_timeout,\n    read_local_media_file,\n)\n",
         "    inline_media_bytes,\n    inline_media_container,\n)\n"),
        ('''\
        # Never hand a client-supplied URL to ffprobe: its internal HTTP client
        # would bypass the shared domain and redirect policy. Resolve it through
        # the guarded downloader first, then probe the resulting bytes in-process.
        if isinstance(path_or_data, str) and path_or_data.startswith(
            ("http://", "https://")
        ):
            timeout = media_url_timeout(10)
            path_or_data = download_remote_media(path_or_data, timeout=timeout)

        if isinstance(path_or_data, bytes):
            source = BytesIO(path_or_data)
        elif (
            isinstance(path_or_data, str)
            and path_or_data.startswith("data:")
            and ";base64," in path_or_data
        ):
            source = BytesIO(base64.b64decode(path_or_data.split(";base64,")[1]))
        else:
            source = path_or_data  # local path or file://
        try:
            if isinstance(source, str):
                if source.startswith("file://"):
                    source = unquote(urlparse(source).path)
                source = local_media_decoder_source(source)
''', """\
        source = BytesIO(inline_media_container(path_or_data))
        try:
"""),
        ('''\
        elif isinstance(image, str):
            if image.startswith("http://") or image.startswith("https://"):
                timeout = media_url_timeout(3)
                with BytesIO(download_remote_media(image, timeout=timeout)) as bio:
                    image_obj = copy.deepcopy(Image.open(bio))
            elif image.startswith("file://"):
                image_obj = Image.open(
                    BytesIO(read_local_media_file(unquote(urlparse(image).path)))
                )
            elif image.startswith("data:image"):
                if "base64," in image:
                    _, base64_data = image.split("base64,", 1)
                    data = base64.b64decode(base64_data)
                    with BytesIO(data) as bio:
                        image_obj = copy.deepcopy(Image.open(bio))
            else:
                image_obj = Image.open(BytesIO(read_local_media_file(image)))
''', '''\
        elif isinstance(image, str):
            image_obj = Image.open(BytesIO(inline_media_bytes(image)))
'''),
    ],
    "srt/multimodal/processors/mimo_audio.py": [
        ('''\
            if isinstance(audio, bytes):
                file = io.BytesIO(audio)
            elif isinstance(audio, str):
                if audio.startswith("data:"):
                    file = io.BytesIO(
                        pybase64.b64decode(audio.split(",")[1], validate=True)
                    )
                elif audio.startswith("http://") or audio.startswith("https://"):
                    dl_start = time.perf_counter()
                    timeout = media_io.media_url_timeout(5)
                    try:
                        content = media_io.download_remote_media(audio, timeout=timeout)
                        dl_elapsed_ms = (time.perf_counter() - dl_start) * 1000
                        if dl_elapsed_ms > 1000.0:
                            logger.warning(
                                f"Slow audio download: {dl_elapsed_ms:.2f}ms, "
                                f"size={len(content) / 1024:.1f}KB, url={audio}"
                            )
                        file = io.BytesIO(content)
                    except Exception as e:
                        dl_elapsed_ms = (time.perf_counter() - dl_start) * 1000
                        logger.error(
                            f"Failed to download audio: {dl_elapsed_ms:.2f}ms, "
                            f"error={type(e).__name__}: {e}, url={audio}"
                        )
                        raise
                elif audio.startswith("file://"):
                    file = media_io.local_media_decoder_source(
                        unquote(urlparse(audio).path)
                    )
                else:
                    file = media_io.local_media_decoder_source(audio)
''', '''\
            if isinstance(audio, (bytes, str)):
                file = io.BytesIO(media_io.inline_media_container(audio))
'''),
    ],
    "srt/multimodal/processors/moss_vl.py": [
        ("    download_remote_media,\n    get_video_bytes,\n",
         "    get_video_bytes,\n    inline_media_container,\n"),
    ],
    "srt/multimodal/processors/inkling.py": [
        ("    CLIENT_MEDIA_EXCEPTIONS,\n    download_remote_media,\n    media_url_timeout,\n)\n",
         "    CLIENT_MEDIA_EXCEPTIONS,\n    inline_media_bytes,\n)\n"),
        ('''\
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            return (
                base64.b64decode(payload) if ";base64" in header else payload.encode()
            )
        if url.startswith(("http://", "https://")):
            return download_remote_media(url, timeout=media_url_timeout(30))
''', "        return inline_media_bytes(url)\n"),
    ],
    "srt/multimodal/inkling/image_processing.py": [
        ('''\
        path = image[len("file://") :] if image.startswith("file://") else image
        return read_local_media_file(path)
''', f"        raise ValueError({INLINE_ONLY!r})\n"),
    ],
    "srt/multimodal/audio_from_video.py": [
        ('''\
    if isinstance(source, bytes) and not source:
        raise AudioContainerDecodeError()
    if isinstance(source, str) and source.startswith(("http://", "https://")):
        from sglang.srt.multimodal.media_io import (
            download_remote_media,
            media_url_timeout,
        )

        source = download_remote_media(source, timeout=media_url_timeout(5))
''', '''\
    from sglang.srt.multimodal.media_io import inline_media_container

    source = inline_media_container(source)
'''),
    ],
    "srt/multimodal/processors/dots_note_omni_video_core/preprocess.py": [
        ('''\
def _make_video_decoder(video_bytes):
''', '''\
def _make_video_decoder(video_bytes):
    from sglang.srt.multimodal.media_io import inline_media_container

    video_bytes = inline_media_container(video_bytes)
'''),
        ('''\
    try:
        samples = AudioDecoder(
            video_bytes, sample_rate=sample_rate, num_channels=1
''', '''\
    from sglang.srt.multimodal.media_io import inline_media_container

    try:
        samples = AudioDecoder(
            inline_media_container(video_bytes), sample_rate=sample_rate, num_channels=1
'''),
    ],
    "srt/multimodal/processors/transformers_auto.py": [
        ("        # TODO: video loading when needed\n",
         "        if video_data:\n"
         "            raise ValueError(\"Video input is not supported by the Transformers backend\")\n"),
    ],
    "srt/multimodal/processors/bailing_mm.py": [
        ("from sglang.srt.multimodal.media_io import ImageData, VideoData\n",
         "from sglang.srt.multimodal.media_io import ImageData, VideoData, inline_media_bytes, inline_media_container\n"),
        ('                    "video_url": {"url": self._request_url(item)},\n',
         '                    "video_url": {"url": self._request_url(item, inline_media_container, "video/mp4")},\n'),
    ],
    "srt/multimodal/inkling/feature_extraction.py": [
        ('''\
        path = audio[len("file://") :] if audio.startswith("file://") else audio
        return read_local_media_file(path)
''', f"        raise ValueError({INLINE_ONLY!r})\n"),
    ],
}


def definition(tree, qualname):
    scope, node = tree.body, None
    for name in qualname.split("."):
        matches = [n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   and n.name == name]
        if len(matches) != 1:
            raise ValueError(f"expected one definition of {qualname}")
        node = matches[0]
        scope = node.body
    return node


def harden(path, source):
    tree = ast.parse(source)
    spans = []
    for qualname, replacement in DEFINITIONS.get(path, {}).items():
        node = definition(tree, qualname)
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        spans.append((start, node.end_lineno, replacement))
    lines = source.splitlines(keepends=True)
    for start, end, replacement in sorted(spans, reverse=True):
        lines[start - 1:end] = [replacement]
    result = "".join(lines)
    for old, new in TEXT_EDITS.get(path, []):
        if result.count(old) != 1:
            raise ValueError(f"unsupported {path} source; review media policy before building")
        result = result.replace(old, new)
    compile(result, path, "exec")
    return result


def patch(root):
    sources = {path: (root / path).read_text() for path in SOURCE_HASHES}
    for path, source in sources.items():
        if hashlib.sha256(source.encode()).hexdigest() != SOURCE_HASHES[path]:
            raise ValueError(f"unsupported {path} source; review media policy before building")
    for path, source in sources.items():
        (root / path).write_text(harden(path, source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="sglang Python package directory")
    patch(parser.parse_args().root)
