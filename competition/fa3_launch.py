"""The organisers' preview (relaxed_repeats.py beside this file, upstream f46dfdbb, byte for byte) with ONE launch override
added to every launch of BOTH sides of the rows in FA3_ROWS: --attn_implementation=flash_attention_3.

Why: the kit's config of gpt-oss-20b-smpo-ep8 pins attn_implementation: flash_attention_4, which does not import in the
hopper-1.3.0 image (the owner's question to the organisers, #support, Sun 13 Dec 2026 00:08), and the kit's `run` passes no
backend option (launching.launch_overrides gives --model_revision only). The organisers' answer, apsys, 00:34: "yeah, we'll
accept FlashAttention 3 for this SMPO row on H200. use the same version for base and head and note it in the writeup."
How: the way relaxed_repeats.py moves the kit's rules, in this process only: compare.run reads launch_overrides as a module
global at call time; the replacement returns the kit's own overrides plus the one flag; Job.overrides is one tuple for both
sides (launching.launch: launch_command(job.row, config, job.overrides)) and is part of every launch's identity
(launching._launch_settings), so no receipt of another backend is ever read back. No kit file changes (kit_modified stays
false); the config YAML is untouched; relaxed_repeats.py runs untouched.
Refuses (SystemExit, before any launch): a row outside FA3_ROWS, a row whose config does not pin flash_attention_4 (then
there is nothing to replace), relaxed_repeats.py not at its sha256.
Usage, from the root of the checkout (as the job body runs the preview): python3 <this file> preview run <row> [...]
Made Sun 13 Dec 2026 by the card package job (the Orchestrator's ask of 01:36, item 4)."""

import hashlib
import os
import runpy
import sys
from pathlib import Path

sys.path[0] = os.getcwd()  # as relaxed_repeats.py: the checkout's kit, nothing beside this file
sys.dont_write_bytecode = True

FLAG = "--attn_implementation=flash_attention_3"
FA3_ROWS = frozenset({"gpt-oss-20b-smpo-ep8"})  # the organisers' words cover this row only (apsys 00:34)
PREVIEW = Path(__file__).resolve().parent / "relaxed_repeats.py"
PREVIEW_SHA256 = "1242960dba788b1c55849dc49e384101f89d4f2a1778bba9f6553b3f949cd5d2"


def main(argv):
    if len(argv) < 3 or argv[:2] != ["preview", "run"]:
        raise SystemExit("fa3_launch.py runs `preview run <row> [...]` only")
    row_id = argv[2]
    if row_id not in FA3_ROWS:
        raise SystemExit(f"{row_id}: FA3 on both sides is allowed for {', '.join(sorted(FA3_ROWS))} only")
    if hashlib.sha256(PREVIEW.read_bytes()).hexdigest() != PREVIEW_SHA256:
        raise SystemExit(f"{PREVIEW} is not upstream f46dfdbb's byte for byte (sha256 {PREVIEW_SHA256[:8]})")
    from scripts.benchmarks.reference import compare  # noqa: E402  (the same module object relaxed_repeats.py imports)

    kit_overrides = compare.launch_overrides

    def launch_overrides(row, template):
        out = list(kit_overrides(row, template))
        if row["id"] != row_id or template.get("attn_implementation") != "flash_attention_4":
            raise SystemExit(f"{row['id']}: its config pins {template.get('attn_implementation')!r}, not flash_attention_4: "
                             "nothing for FA3 to replace")
        if any(x.startswith("--attn_implementation") for x in out):
            raise SystemExit("the kit already passes an attention override: run without fa3_launch.py")
        return out + [FLAG]

    compare.launch_overrides = launch_overrides
    print(f"[fa3] {row_id}: every launch of BOTH sides adds {FLAG} (the config pins flash_attention_4, absent in "
          "hopper-1.3.0; apsys 00:34: FA3 accepted for this SMPO row on H200, the same for base and head)", flush=True)
    sys.argv = [str(PREVIEW), *argv]
    runpy.run_path(str(PREVIEW), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
