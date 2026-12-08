"""The Model file a run loads: one Model at one Quantization.

LocalAI and Ollama load the same GGUF file. vLLM loads a different build of the
same Model (#30), named by its Hugging Face repo and revision, so its results are
recorded with ``revision`` and ``quantization`` as well.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    name: str
    sha256: str | None
    """Checksum recorded when the file was downloaded; ``None`` if it was not recorded."""
    revision: str | None = None
    """The Hugging Face revision, for a Model file loaded from a repo rather than a GGUF file."""
    quantization: str | None = None
    """Recorded where it is not evident from the file name (``W4A16, compressed-tensors``)."""

    def to_dict(self) -> dict[str, str | None]:
        fields: dict[str, str | None] = {"name": self.name, "sha256": self.sha256}
        # Left out when unset, so the GGUF runs' result files keep their shape.
        if self.revision is not None:
            fields["revision"] = self.revision
        if self.quantization is not None:
            fields["quantization"] = self.quantization
        return fields
