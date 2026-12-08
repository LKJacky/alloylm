import hashlib
import json
from collections import OrderedDict

from alloylm.utils import get_logger


class InferBank:
    #  save inference information (input_ids, labels, etc.) for each inference request
    def __init__(self, max_num_items=128 * 8 * 50):
        self.bank = OrderedDict()
        self.max_num_items = max_num_items

    def add_raw(self, key, value):
        self.bank[key] = value
        if len(self.bank) > self.max_num_items:
            # Dropping the entry is the free: popitem() is the last reference we hold, and
            # Ray reclaims an object once nothing points at it.  Ray 2.60 has no
            # ray.internal.free left to call (that call used to abort the whole run here).
            self.bank.popitem(last=False)
            get_logger().warning(
                f"InferBank reached its {self.max_num_items}-item capacity; evicting the oldest entry"
            )

    def add(self, messages, info: dict):
        key = self.hash_messages(messages)
        self.add_raw(key, info)

    def retrieve_infer_info(self, messages):
        key = self.hash_messages(messages)
        return self.bank.get(key)

    @classmethod
    def normalize_messages(cls, messages):
        """Keep only the meaningful, non-empty fields of every message.

        * only ``cls.HASH_KEYS`` survive, so extra metadata cannot change the hash;
        * ``None`` and empty strings (also empty lists/dicts) are dropped, since
          ``"content": ""`` and no content mean the same thing;
        * nested dicts/lists are normalized the same way, so a content block that
          gained an empty ``cache_control`` hashes like the original.

        Values that are not a dict (a plain string message) are kept as they are.
        """

        # Only these keys take part in the hash: chat templates and callers routinely add
        # bookkeeping fields (timestamps, ids, cache flags, usage) that differ between two
        # otherwise identical requests and would otherwise make the lookup miss.
        HASH_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name", "function_call")

        def clean(value):
            if isinstance(value, dict):
                out = {}
                for k, v in value.items():
                    v = clean(v)
                    if v is None or v == "" or v == [] or v == {}:
                        continue
                    out[k] = v
                return out
            if isinstance(value, list):
                return [clean(v) for v in value]
            return value

        normalized = []
        for message in messages:
            if isinstance(message, dict):
                kept = {k: message[k] for k in HASH_KEYS if k in message}
                kept = clean(kept)
                # role is what makes a message a message: keep it even if somehow empty
                for key in ["role", "content"]:
                    kept[key] = message[key]
                normalized.append(kept)
            else:
                normalized.append(message)
        return normalized

    @classmethod
    def hash_messages(cls, messages):
        # make sure the last message is from the assistant, otherwise we will not be able to get the correct inference information
        for i in range(len(messages), 1, -1):
            if messages[i - 1]["role"] == "assistant":
                break
        assert i > 0, "No assistant message found in messages"
        messages = cls.normalize_messages(messages[:i])
        serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode()).hexdigest()
