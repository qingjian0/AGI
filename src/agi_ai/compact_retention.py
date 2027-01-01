"""Lossless compact replay for bounded byte/Boolean tensors."""
import json
import struct
import zlib

import torch


def pack_replay(records):
    """Serialize observed categorical tensors with dtype/shape; no source regeneration."""
    meta = []
    chunks = []
    for record in records:
        fields = []
        for t in record:
            if t.dtype not in (torch.long, torch.float32, torch.bool):
                raise ValueError("unsupported tensor dtype")
            if not torch.isfinite(t).all() or not ((t >= 0) & (t <= 255) & (t == t.to(torch.uint8))).all():
                raise ValueError("not lossless byte-valued data")
            fields.append((str(t.dtype), list(t.shape)))
            chunks.append(t.detach().cpu().to(torch.uint8).numpy().tobytes())
        meta.append(fields)
    header = json.dumps(meta, separators=(",", ":")).encode()
    return struct.pack("<I", len(header)) + header + zlib.compress(b"".join(chunks), level=9)


def unpack_replay(blob):
    size = struct.unpack_from("<I", blob)[0]
    meta = json.loads(blob[4:4 + size])
    body = bytearray(zlib.decompress(blob[4 + size:]))
    result, offset = [], 0
    for fields in meta:
        record = []
        for dtype, shape in fields:
            n = 1
            for x in shape:
                n *= x
            t = torch.frombuffer(body, dtype=torch.uint8, count=n, offset=offset).clone()
            record.append(t.reshape(shape).to({"torch.int64": torch.long,
                                               "torch.float32": torch.float32,
                                               "torch.bool": torch.bool}[dtype]))
            offset += n
        result.append(tuple(record))
    if offset != len(body):
        raise ValueError("invalid replay payload")
    return result


def embedding_anchor(model):
    """Small old embedding snapshot; no gradient history or examples."""
    return model.embedding.weight.detach().to(torch.float16).clone()


def anchor_loss(model, anchor):
    return (model.embedding.weight - anchor.to(model.embedding.weight.dtype)).square().mean()
