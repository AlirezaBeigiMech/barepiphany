"""Run Qwen3.5-2B on the Pi without an operating system, or on Linux for comparison."""
import argparse
import csv
import mmap
from pathlib import Path
import re
import runpy
import socket
import struct
import subprocess
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3.5-2B-Q4_K_M.gguf"
# A 2-bit copy of the word table. scripts/qwen.sh creates it.
SCREEN = ROOT / "build" / "qwen" / "screen.gguf"
LAYERS = 24

# The engine expects the tensors of each layer in this order.
COMMON = ["attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]
RECURRENT = COMMON + ["attn_qkv.weight", "attn_gate.weight", "ssm_a", "ssm_alpha.weight", "ssm_beta.weight",
                      "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"]
ATTENTION = COMMON + ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                      "attn_q_norm.weight", "attn_k_norm.weight"]
ROW_BYTES = {0: (1, 4), 8: (32, 34), 10: (256, 84), 12: (256, 144), 13: (256, 176), 14: (256, 210)}


class Model:
    """Reads the parts of a GGUF file that the engine needs."""

    def __init__(self, path):
        with open(path, "rb") as file:
            self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        self.place = 4
        if self.data[:4] != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file.")
        self.number("I")
        tensor_count, value_count = self.number("Q"), self.number("Q")
        values = {}
        for _ in range(value_count):
            name = self.text()
            values[name] = self.value(self.number("I"))
        self.words = values["tokenizer.ggml.tokens"]
        self.kinds = values["tokenizer.ggml.token_type"]
        self.merges = values["tokenizer.ggml.merges"]
        # The word list shows each byte as one printable character.
        printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
        hidden = [byte for byte in range(256) if byte not in printable]
        self.letters = [chr(byte) if byte in printable else chr(256 + hidden.index(byte)) for byte in range(256)]
        self.tensors = {}
        for _ in range(tensor_count):
            name = self.text()
            shape = [self.number("Q") for _ in range(self.number("I"))]
            self.tensors[name] = (shape, self.number("I"), self.number("Q"))
        self.start = (self.place + 31) // 32 * 32

    def number(self, code):
        value = struct.unpack_from("<" + code, self.data, self.place)[0]
        self.place += struct.calcsize("<" + code)
        return value

    def text(self):
        size = self.number("Q")
        self.place += size
        return self.data[self.place - size:self.place].decode("utf-8", "replace")

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind == 9:
            item = self.number("I")
            return [self.value(item) for _ in range(self.number("Q"))]
        return self.number({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
                            10: "Q", 11: "q", 12: "d"}[kind])

    def names(self):
        yield "token_embd.weight"
        yield "output_norm.weight"
        for layer in range(LAYERS):
            for part in ATTENTION if layer % 4 == 3 else RECURRENT:
                yield f"blk.{layer}.{part}"

    def tensor(self, name):
        """Returns the header and the raw data in pieces."""
        shape, kind, offset = self.tensors[name]
        columns, rows = shape[0], shape[1] if len(shape) > 1 else 1
        block, size = ROW_BYTES[kind]
        left = columns // block * size * rows
        first = self.start + offset
        if name.endswith("ssm_conv1d.weight"):
            # Store the four filter steps one after another so the engine can process channels together.
            data = struct.unpack(f"<{left // 4}f", self.data[first:first + left])
            yield struct.pack("<3I", kind, rows, columns)
            yield struct.pack(f"<{left // 4}f", *(data[i] for step in range(4) for i in range(step, len(data), 4)))
            return
        yield struct.pack("<3I", kind, columns, rows)
        for place in range(first, first + left, 1 << 20):
            yield self.data[place:min(place + (1 << 20), first + left)]

    def decode(self, tokens):
        """Undo the GPT-2 mapping from bytes to printable characters."""
        text = "".join(self.words[token] for token in tokens)
        return bytes(self.letters.index(letter) if letter in self.letters else 63 for letter in text).decode("utf-8", "replace")


class Tokenizer:
    """Splits text into tokens with the rules and merges stored in the model file."""

    def __init__(self, model):
        self.letters = model.letters
        self.ids = {word: i for i, word in enumerate(model.words)}
        self.ranks = {merge: i for i, merge in enumerate(model.merges)}
        # Types 3 and 4 are special words such as <|im_start|>.
        special = [word for word, kind in zip(model.words, model.kinds) if kind in (3, 4)]
        special.sort(key=len, reverse=True)
        self.special = re.compile("(" + "|".join(map(re.escape, special)) + ")")
        letter, mark, number = (self.characters(kind) for kind in "LMN")
        self.pieces = re.compile(
            f"'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\\r\\n{letter}{number}]?[{letter}{mark}]+|"
            f"[{number}]| ?[^\\s{letter}{mark}{number}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")

    @staticmethod
    def characters(kind):
        """Returns all Unicode characters of one kind as ranges for a regular expression."""
        ranges, start = [], None
        for code in range(sys.maxunicode + 2):
            inside = code <= sys.maxunicode and unicodedata.category(chr(code))[0] == kind
            if inside and start is None:
                start = code
            elif not inside and start is not None:
                ranges.append(f"\\U{start:08x}-\\U{code - 1:08x}")
                start = None
        return "".join(ranges)

    def merge(self, piece):
        """Joins neighboring parts, always taking the earliest rule in the model's list."""
        parts = [self.letters[byte] for byte in piece.encode("utf-8")]
        while len(parts) > 1:
            pairs = [self.ranks.get(f"{a} {b}", len(self.ranks)) for a, b in zip(parts, parts[1:])]
            best = min(pairs)
            if best == len(self.ranks):
                break
            i = pairs.index(best)
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.ids[part] for part in parts]

    def encode(self, text):
        tokens = []
        for part in self.special.split(text):
            if self.special.fullmatch(part):
                tokens.append(self.ids[part])
            else:
                for piece in self.pieces.findall(part):
                    tokens += self.merge(piece)
        return tokens


# Every question starts with this text. The engine keeps its state after reading it once.
OPENING = "<|im_start|>system\nAnswer in English. Be concise.<|im_end|>\n<|im_start|>user\n"


def question(text):
    return OPENING + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Engine:
    def __init__(self, model, linux):
        self.model = model
        self.tokenizer = Tokenizer(model)
        self.opening = self.tokenizer.encode(OPENING)
        if linux:
            process = subprocess.Popen([str(ROOT / "build/qwen/qwen")], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.output, self.input = process.stdin, process.stdout
        else:
            boot = runpy.run_path(str(ROOT / "scripts/ethernet-boot.py"))
            boot["upload"]((ROOT / "build/qwen-circle/kernel8-rpi4.img").read_bytes())
            sock = boot["connect"](8041)
            sock.settimeout(900)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(b"CAMERA01")
            self.output, self.input = sock.makefile("wb"), sock.makefile("rb")
        start, size = time.monotonic(), 0
        for name in model.names():
            for piece in model.tensor(name):
                self.output.write(piece)
                size += len(piece)
        for piece in Model(SCREEN).tensor("token_embd.weight"):
            self.output.write(piece)
            size += len(piece)
        self.output.flush()
        if self.input.read(8) != b"LOADED01":
            raise OSError("The engine could not load the weights.")
        seconds = time.monotonic() - start
        print(f"Loaded {size / 1e6:.0f} MB in {seconds:.1f} s.", flush=True)
        # Read the opening text now so that the first question does not wait for it.
        self.answer("Hi", 1)

    def answer(self, text, reply, show=False):
        """Asks one question in a new conversation."""
        return self.ask(self.tokenizer.encode(question(text)), reply, show=show, opening=len(self.opening))

    def ask(self, prompt, reply, cores=4, fast=True, stop=True, show=False, candidates=64, opening=0):
        """Returns the reply tokens and a row of measurements. The first `opening` tokens are reused if possible."""
        if prompt[:opening] != self.opening[:opening]:
            opening = 0
        self.output.write(struct.pack(f"<7I{len(prompt)}I", len(prompt), reply, cores, fast, stop, candidates, opening, *prompt))
        self.output.flush()
        tokens, times = [], []
        while True:
            record = self.input.read(8)
            if len(record) != 8:
                raise OSError("The engine stopped.")
            token, elapsed = struct.unpack("<2I", record)
            if token == 0xFFFFFFFF:
                break
            tokens.append(token)
            times.append(elapsed / 1e6)
            if show and self.model.words[token] != "<|im_end|>":
                print(self.model.decode([token]), end="", flush=True)
        clock, temperature = struct.unpack("<2I", self.input.read(8))
        generated = len(times) - 1
        return tokens, {
            "prompt_tokens": len(prompt), "reused_tokens": opening, "reply_tokens": len(tokens), "cores": cores,
            "clock_mhz": clock // 1000000, "first_token_s": round(times[0], 3), "total_s": round(times[-1], 3),
            "prompt_tokens_per_s": round((len(prompt) - opening) / times[0], 3),
            "reply_tokens_per_s": round(generated / (times[-1] - times[0]), 3) if generated else "",
            "temperature_c": temperature}


# Two layers of variation: how the Pi is used, and how long the conversation is.
SCENARIOS = [
    # name, prompt tokens, reply tokens, cores, fast clock
    ("baseline", 32, 32, 4, True), ("3 cores", 32, 24, 3, True), ("2 cores", 32, 24, 2, True),
    ("1 core", 32, 16, 1, True), ("4 cores at 600 MHz", 32, 16, 4, False),
    ("prompt 128", 128, 32, 4, True), ("prompt 512", 512, 32, 4, True), ("prompt 1024", 1024, 32, 4, True),
    ("long reply", 32, 256, 4, True), ("baseline repeated", 32, 32, 4, True)]
QUESTIONS = [
    ("chat: greeting", "Hello! How are you?"),
    ("chat: fact", "What is the capital of France? Answer in one short sentence."),
    ("chat: explanation", "Explain autofocus in one sentence."),
    ("chat: arithmetic", "What is 17 + 25? Reply with only the number."),
    ("chat: detections", "The camera sees two cups on the left and one blue bottle on the right. "
                         "How many cups are there and where is the bottle?")]


def benchmark(engine, path):
    passage = engine.tokenizer.encode("The Raspberry Pi is a small computer used to teach programming, build robots and "
                                      "run experiments. People connect sensors, cameras and motors to it. " * 40)
    rows = []
    for name, prompt, reply, cores, fast in SCENARIOS:
        _, row = engine.ask(passage[:prompt], reply, cores, fast, stop=False)
        rows.append({"scenario": name, **row, "answer": ""})
        print(f"{name}: prompt {row['prompt_tokens_per_s']} tokens/s, reply {row['reply_tokens_per_s']} tokens/s, "
              f"{row['clock_mhz']} MHz, {row['temperature_c']} C", flush=True)
    for name, text in QUESTIONS:
        tokens, row = engine.answer(text, 96)
        answer = engine.model.decode(tokens).replace("<|im_end|>", "").strip()
        rows.append({"scenario": name, **row, "answer": answer})
        print(f"{name}: first token {row['first_token_s']} s, reply {row['reply_tokens_per_s']} tokens/s: {answer}", flush=True)
    with open(path, "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux", action="store_true", help="Run build/qwen/qwen here instead of using the Pi")
    parser.add_argument("--benchmark", type=Path, metavar="CSV", help="Measure all scenarios and save a new CSV file")
    arguments = parser.parse_args()
    try:
        if arguments.benchmark and arguments.benchmark.exists():
            raise OSError("Choose a new CSV path to preserve earlier runs.")
        engine = Engine(Model(MODEL), arguments.linux)
        if arguments.benchmark:
            benchmark(engine, arguments.benchmark)
        else:
            print("Type a question. Each question starts a new conversation. Use an empty line to quit.")
            while True:
                text = input("> ")
                if not text:
                    break
                _, row = engine.answer(text, 256, show=True)
                print(f"\n[{row['first_token_s']} s to first token, {row['reply_tokens_per_s']} tokens/s]")
    except (OSError, ValueError) as error:
        sys.exit(str(error))
