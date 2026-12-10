"""Remove the exact old root prefix after an existing Feishu upload is verified.

Upload the final report with the existing feishu.sh first. This task adapter
only supplies the block deletion missing from that CLI. Default mode is read-only.
"""

import argparse
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def root_children(snapshot):
    return next(block["children"] for block in snapshot["blocks"] if block["block_id"] == snapshot["document_id"])


def upload_roots(upload_state):
    return [upload_state["relations"][temporary] for temporary in upload_state["converted"]["first_level_block_ids"]]


def verify_new_blocks(snapshot, roots):
    blocks = {block["block_id"]: block for block in snapshot["blocks"]}
    stack, seen = list(roots), set()
    files = images = 0
    while stack:
        identity = stack.pop()
        if identity in seen:
            raise ValueError("Duplicate or cyclic new block identity")
        seen.add(identity)
        block = blocks[identity]
        kind = block["block_type"]
        if kind == 23:
            if not block.get("file", {}).get("token"):
                raise ValueError("New report contains an unfinished file block")
            files += 1
        elif kind == 27:
            if not block.get("image", {}).get("token"):
                raise ValueError("New report contains an unfinished image block")
            images += 1
        stack.extend(block.get("children", []))
    return dict(root_blocks=len(roots), descendant_blocks=len(seen), file_blocks=files, image_blocks=images)


def deletion_range(old, remaining, new, batch_size):
    if remaining < 0 or remaining > len(old):
        raise ValueError("Invalid remaining old block count")
    start, end = max(0, remaining - batch_size), remaining
    before = old[:remaining] + new
    after = old[:start] + new
    return dict(start_index=start, end_index=end, block_ids=old[start:end], before_root_children=before, after_root_children=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Read and save a deletion preview (default)")
    mode.add_argument("--apply", action="store_true", help="Delete only the verified old root prefix")
    parser.add_argument("--baseline", type=Path, required=True, help="Fresh read --blocks JSON saved immediately before the final report upload")
    parser.add_argument("--upload-result", type=Path, required=True, help="Successful receipt JSON from the existing feishu.sh upload")
    parser.add_argument("--output", type=Path, default=HERE / "restructure_execution")
    parser.add_argument("--batch-size", type=int, default=1, help="Root blocks per request; default 1 uses the official SDK example, without assuming an undocumented maximum")
    parser.add_argument("--feishu-module", type=Path, default=Path.home() / "initial/tools/feishu/feishu.py")
    parser.add_argument("--credentials", type=Path, default=Path(os.environ.get("FEISHU_CREDENTIALS", Path.home() / "initial/tools/feishu/credentials.json")))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    baseline = read_json(args.baseline)
    receipt = read_json(args.upload_result)
    if receipt.get("status") != "succeeded":
        raise ValueError("Upload receipt is not succeeded; resolve the existing upload first")
    state = read_json(Path(receipt["state_file"]))
    if not state.get("complete") or state.get("document_id") != baseline["document_id"]:
        raise ValueError("Upload is incomplete or belongs to another document")
    if receipt["document_url"] != baseline["document_url"]:
        raise ValueError("Document URL differs from baseline")
    old, new = root_children(baseline), upload_roots(state)
    if not old or not new or set(old) & set(new):
        raise ValueError("Expected nonempty disjoint old/new root sets")
    spec = importlib.util.spec_from_file_location("initial_feishu_task_adapter", args.feishu_module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    journal_path = args.output / "journal.json"
    with module.locked(args.output / "execution.lock"):
        api = module.FeishuClient(module.read_config(args.credentials.expanduser()))
        try:
            snapshot = module.read_document(api, baseline["document_url"], include_blocks=True)
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(args.output / "latest_before.json", snapshot)
            proof = verify_new_blocks(snapshot, new)
            journal = read_json(journal_path) if journal_path.exists() else dict(document_id=baseline["document_id"], old_root_children=old, new_root_children=new, steps=[])
            if journal["document_id"] != baseline["document_id"] or journal["old_root_children"] != old or journal["new_root_children"] != new:
                raise ValueError("Existing deletion journal belongs to a different baseline/upload")
            current = root_children(snapshot)
            removed = sum(step["end_index"] - step["start_index"] for step in journal["steps"] if step.get("verified_after"))
            remaining = len(old) - removed
            pending = next((step for step in journal["steps"] if not step.get("verified_after")), None)
            if pending:
                if current == pending["after_root_children"]:
                    pending["verified_after"] = True
                    pending["recovered_by_readback"] = True
                    remaining = pending["start_index"]
                    write_json(journal_path, journal)
                elif current != pending["before_root_children"]:
                    raise ValueError("Uncertain previous deletion and remote root differs from both saved states")
            if current != old[:remaining] + new:
                raise ValueError("Current root IDs differ from the exact old prefix plus final uploaded report; no deletion")
            plan = dict(
                status="preview",
                document_url=baseline["document_url"],
                current_revision=snapshot["revision_id"],
                remaining_old_roots=remaining,
                protected_new_roots=new,
                verified_new_media=proof,
                batch_size=args.batch_size,
                revision_note="Sent as API version parameter; not a proven concurrency lock. Root identities checked before/after every operation; arrange serial document writes.",
            )
            write_json(args.output / "plan.json", plan)
            if not args.apply:
                print(json.dumps({key: value for key, value in plan.items() if key != "protected_new_roots"}, ensure_ascii=False))
                return
            while remaining:
                step = next((step for step in journal["steps"] if not step.get("verified_after")), None)
                if step is None:
                    step = {**deletion_range(old, remaining, new, args.batch_size), "client_token": str(uuid.uuid4())}
                    journal["steps"].append(step)
                root = api.request("GET", f"/docx/v1/documents/{baseline['document_id']}/blocks/{baseline['document_id']}", retry=True)["block"]
                if root.get("children", []) != step["before_root_children"]:
                    raise ValueError("Remote root changed immediately before deletion; stopped")
                revision = api.request("GET", f"/docx/v1/documents/{baseline['document_id']}", retry=True)["document"]["revision_id"]
                step["requested_revision"] = revision
                write_json(journal_path, journal)
                try:
                    response = api.request(
                        "DELETE",
                        f"/docx/v1/documents/{baseline['document_id']}/blocks/{baseline['document_id']}/children/batch_delete",
                        params={"document_revision_id": revision, "client_token": step["client_token"]},
                        json={key: step[key] for key in ["start_index", "end_index"]},
                    )
                    step["response"] = response
                    write_json(journal_path, journal)
                except module.FeishuError:
                    step["response_uncertain"] = True
                    write_json(journal_path, journal)
                    raise ValueError("Deletion response uncertain; rerun --plan first to read back the saved before/after states, then resume with the same journal") from None
                root = api.request("GET", f"/docx/v1/documents/{baseline['document_id']}/blocks/{baseline['document_id']}", retry=True)["block"]
                if root.get("children", []) != step["after_root_children"]:
                    raise ValueError("Root IDs after deletion differ from the exact expected result; stopped")
                step["verified_after"] = True
                remaining = step["start_index"]
                write_json(journal_path, journal)
            final = module.read_document(api, baseline["document_url"], include_blocks=True)
            if root_children(final) != new:
                raise ValueError("Final root does not consist exactly of the uploaded report")
            proof = verify_new_blocks(final, new)
            write_json(args.output / "final_readback.json", final)
            result = dict(status="succeeded", document_url=baseline["document_url"], revision=final["revision_id"], old_roots_deleted=len(old), verified_new_media=proof, batches=len(journal["steps"]))
            write_json(args.output / "result.json", result)
            print(json.dumps(result, ensure_ascii=False))
        except module.FeishuError as error:
            raise ValueError(str(error)) from None
        finally:
            api.client.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        print(json.dumps(dict(status="failed", error=str(error)), ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None
