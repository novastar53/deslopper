"""Load the CPU en_core_web_trf weights without copying the nested MessagePack blobs."""
import os
from pathlib import Path
import struct
from unittest.mock import patch


class Archive:
    """Seekable view of the torch.save archive at the end of an open file."""

    def __init__(self, stream, start):
        self.stream = stream
        self.start = start
        self.seek(0)

    def tell(self):
        return self.stream.tell() - self.start

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self.tell() + offset
        elif whence == os.SEEK_END:
            target = os.fstat(self.stream.fileno()).st_size - self.start + offset
        else:
            raise ValueError("Invalid seek origin")
        if target < 0:
            raise ValueError("Seek outside checkpoint")
        return self.stream.seek(self.start + target) - self.start

    def readinto(self, buf):
        return self.stream.readinto(buf)

    def read(self, size):
        if size < 0:
            raise ValueError("Unbounded checkpoint read")
        return self.stream.read(size)


def parts(stream):
    # The final shim is a bin32 containing {config: {}, state: bin32}.
    # Validate both length fields before exposing the embedded ZIP to PyTorch.
    size = os.fstat(stream.fileno()).st_size
    header = stream.read(2 * 1024 * 1024)
    marker = b"\x91\xc6"
    fields = b"\x82\xa6config\x80\xa5state\xc6"
    start = header.find(b"PK\x03\x04", 0)
    inner = start - 4
    outer = inner - len(fields) - 4
    if (outer < 2 or header[outer-2:outer] != marker or
            header[outer+4:inner] != fields or
            struct.unpack_from(">I", header, outer)[0] != size - outer - 4 or
            struct.unpack_from(">I", header, inner)[0] != size - start):
        raise ValueError("Unsupported spaCy checkpoint layout")
    # Let Thinc restore the normal graph and shim configuration. The shim
    # receives a zero-length placeholder while its loader reads the file.
    metadata = header[:outer] + struct.pack(">I", len(fields)+4) + fields + bytes(4)
    return metadata, Archive(stream, start)


def load_pipeline():
    import spacy
    import torch
    from spacy_curated_transformers.pipeline.transformer import CuratedTransformer

    original = CuratedTransformer.from_disk
    loaded = []

    def load(pipe, path, *, exclude=()):
        if loaded or "model" in exclude:
            raise ValueError("Expected exactly one curated transformer")
        original(pipe, path, exclude=(*exclude, "model"))
        shim, = [s for node in pipe.model.walk() for s in node.shims]
        with (Path(path) / "model").open("rb") as stream:
            metadata, archive = parts(stream)

            def restore(module, placeholder, device):
                if placeholder or device.type != "cpu" or loaded:
                    raise ValueError("Expected a single CPU state dictionary")
                state = torch.load(archive, map_location="cpu", weights_only=True)
                module.load_state_dict(state, strict=True)
                loaded.append(True)
                return module.to(device)

            with patch.object(shim, "_deserialize_model", restore):
                pipe.model.from_bytes(metadata)
        return pipe

    with patch.object(CuratedTransformer, "from_disk", load):
        nlp = spacy.load("en_core_web_trf")
    if not loaded:
        raise RuntimeError("Transformer weights were not loaded")
    return nlp
