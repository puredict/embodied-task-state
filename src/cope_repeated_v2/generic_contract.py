"""Method-neutral transaction syntax over the same semantic facts and kernel."""

from .patch_contract import (BASE_PROPERTIES, CHECK_PROPERTIES, GROUNDING, LIFECYCLE, MAPPING,
                             NEW_SLOT_SCHEMA, RELATIONS, STRING, STRINGS, obj)

GENERIC_VERSION = "generic-persistent-v2/tx-1"
ASSERTION_SCHEMA = obj({**CHECK_PROPERTIES, "kind": {"const": "validation"}})


def _write(path, value, *, assertion=False):
    properties = {"occurrence_id": STRING, "path": {"const": path}, "value": value}
    if assertion:
        properties["assertion_id"] = STRING
    return obj(properties, required=["occurrence_id", "path", "value"])


WRITE_SCHEMA = {"oneOf": [
    _write("/lifecycle", LIFECYCLE, assertion=True),
    _write("/priority", {"type": "number", "minimum": 0}),
    _write("/grounding_validity", GROUNDING),
    _write("/restore_guard", MAPPING),
    _write("/dependency_ids", STRINGS),
]}
GENERIC_TRANSACTION_SCHEMA = obj({**BASE_PROPERTIES,
    "schema_version": {"const": GENERIC_VERSION},
    "assertions": {"type": "array", "items": ASSERTION_SCHEMA},
    "creates": {"type": "array", "items": obj({"request_id": STRING, "slot": NEW_SLOT_SCHEMA})},
    "writes": {"type": "array", "items": WRITE_SCHEMA},
    "relation_additions": RELATIONS, "relation_removals": RELATIONS,
    "evidence_links": {"type": "array", "items": obj({"occurrence_id": STRING, "evidence_ids": STRINGS})},
})
