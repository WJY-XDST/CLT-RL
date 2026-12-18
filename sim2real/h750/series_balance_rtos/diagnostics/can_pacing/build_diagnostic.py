"""Build an isolated, static CAN pacing experiment without flashing the board.

Run with the project's Python interpreter. Production sources and output files
are read only; generated artifacts go to the ignored build/ subdirectory.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
MDK = ROOT / "MDK-ARM"
BIN = Path("C:/Keil_v5/ARM/ARMCC/bin")

PACING_CODE = r"""
/* Static communication experiment: 1 frame/ms, 250 Hz per motor.
 * Do not use this experiment to validate balance-control performance.
 * The original torque calculation still runs on its original task period.
 */
typedef struct
{
    uint32_t slot_ms;             /* Effective range: 1..4 ms. */
    uint32_t queued[4];           /* FIFO submissions, not confirmed TX counts. */
    uint32_t skipped_busy;
    uint32_t skipped_not_running;
    uint32_t enqueue_failed;
    uint32_t last_can_id;
    uint32_t last_submit_tick;
} LK_CAN_PacingDebug;

volatile LK_CAN_PacingDebug lk_can_pacing = { .slot_ms = 1U };

static void LK_CAN_PacedOutput(VMC_joint *vmcl, VMC_joint *vmcr)
{
    static uint32_t last_slot_tick;
    static uint8_t next_motor;
    uint32_t now = HAL_GetTick();
    uint32_t interval = lk_can_pacing.slot_ms;
    LK_Motor *motor;
    CAN_TxBuffer *frame;
    float reset_speed;

    if (interval < 1U) interval = 1U;
    if (interval > 4U) interval = 4U;
    if ((uint32_t)(now - last_slot_tick) < interval) return;

    /* Skip missed slots instead of replaying a burst after a task overrun. */
    last_slot_tick = now;
    if ((hfdcan1.Instance->CCCR & FDCAN_CCCR_INIT) != 0U)
    {
        lk_can_pacing.skipped_not_running++;
        return;
    }
    if (HAL_FDCAN_GetTxFifoFreeLevel(&hfdcan1) !=
        hfdcan1.Init.TxFifoQueueElmtsNbr)
    {
        lk_can_pacing.skipped_busy++;
        return;
    }

    motor = &lkmotor[next_motor];
    reset_speed = (next_motor < 2U) ? vmcl->reset_speed : vmcr->reset_speed;
    frame = ((rc_Ctrl.isOnline == 1U) && (reset_speed != 0.0f)) ?
            &motor->txBufferInSpeed : &motor->txBufferInTortque;
    if (CAN_Send(&can1, frame) != 0U)
    {
        lk_can_pacing.queued[next_motor]++;
        lk_can_pacing.last_can_id = frame->Identifier;
        lk_can_pacing.last_submit_tick = now;
        next_motor = (uint8_t)((next_motor + 1U) % 4U);
    }
    else
    {
        lk_can_pacing.enqueue_failed++;
    }
}

"""


def run_tool(args: list[str], report: Path) -> str:
    result = subprocess.run(args, cwd=MDK, capture_output=True,
                            text=True, errors="replace")
    output = result.stdout + result.stderr
    report.write_text(output, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Tool failed ({result.returncode}):\n{output}")
    return output


def main() -> None:
    source = ROOT / "control/torque.c"
    original = source.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()
    function = b"void torque_LK(VMC_joint* vmcl,VMC_joint* vmcr)"
    next_function = b"void torque_MIT_DM(VMC_joint* vmcl,VMC_joint* vmcr)"
    start = original.index(function)
    end = original.index(next_function, start)
    send = original.index(b"   if(torque_cnt%2==0)", start, end)
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    helper = PACING_CODE.replace("\n", newline.decode()).encode("ascii")
    modified = (original[:start] + helper + original[start:send] +
                b"    LK_CAN_PacedOutput(vmcl, vmcr);" + newline +
                b"}" + newline + newline + original[end:])
    assert modified.count(b"static void LK_CAN_PacedOutput(") == 1
    assert modified.count(b"    LK_CAN_PacedOutput(vmcl, vmcr);") == 1
    assert modified[modified.index(next_function):] == original[end:]

    # ARMCC 5 response files cannot reliably resolve a Unicode Windows TEMP
    # path. This project's ASCII workspace path works with the installed tools.
    build_root = Path(__file__).resolve().parent / "build"
    build_root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="lk_can_pacing_", dir=build_root))
    (out / "control").mkdir()
    patched_source = out / "control/torque.c"
    patched_source.write_bytes(modified)
    (out / "original_torque.c").write_bytes(original)
    try:
        original.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        encoding = "gb18030"
    patch = "".join(difflib.unified_diff(
        original.decode(encoding).splitlines(True),
        modified.decode(encoding).splitlines(True),
        fromfile="control/torque.c", tofile="control/torque.c"))
    (out / "can_pacing.patch").write_text(patch, encoding="utf-8")

    project = ET.parse(MDK / "project_h7.uvprojx")
    target = project.find("./Targets/Target")
    assert target is not None
    controls = target.find("./TargetOption/TargetArmAds/Cads/VariousControls")
    assert controls is not None
    compiler = [str(BIN / "armcc.exe"), "--cpu", "Cortex-M7.fp.dp",
                "--c99", "--apcs=interwork", "--split_sections", "-O0", "-g", "-c"]
    for define in (controls.findtext("Define") or "").split(","):
        if define.strip():
            compiler.append("-D" + define.strip())
    include_paths = [(MDK / p).resolve() for p in
                     (controls.findtext("IncludePath") or "").split(";") if p]
    include_paths.append(MDK / "RTE/_project_h7")
    compiler.extend("-I" + str(p) for p in include_paths)
    baseline_output = run_tool(
        compiler + [str(source), "-o", str(out / "baseline_torque.o")],
        out / "baseline_compile.log")
    diagnostic_output = run_tool(
        compiler + [str(patched_source), "-o", str(out / "torque.o")],
        out / "diagnostic_compile.log")

    link = (ROOT / "output/project_h7.lnp").read_text(encoding="utf-8")
    old_object = '"..\\output\\torque.o"'
    assert link.count(old_object) == 1
    link = link.replace(old_object, '"' + str(out / "torque.o") + '"')
    link = re.sub(r'--list\s+"[^"]+"',
                  lambda _: '--list "' + str(out / "project_h7_can_pacing.map") + '"', link)
    link = re.sub(r'-o\s+\.\.\\output\\project_h7\.axf',
                  lambda _: '-o "' + str(out / "project_h7_can_pacing.axf") + '"', link)
    assert "..\\output\\project_h7.axf" not in link
    response = out / "diagnostic.lnp"
    response.write_text(link, encoding="utf-8")
    link_output = run_tool(
        [str(BIN / "armlink.exe"), "--via", str(response)], out / "link.log")
    run_tool([str(BIN / "fromelf.exe"), "--i32combined", "--output",
              str(out / "project_h7_can_pacing.hex"),
              str(out / "project_h7_can_pacing.axf")], out / "hex.log")

    # Supply a project which can open the already linked diagnostic image.
    # A future full build of this project uses the same isolated torque source.
    for node in project.iter("FilePath"):
        node.text = str(patched_source if node.text and node.text.lower().endswith("\\torque.c")
                        else (MDK / (node.text or "")).resolve())
    controls.find("IncludePath").text = ";".join(str(p) for p in include_paths)
    for tag in ("OutputDirectory", "ListingPath"):
        node = target.find("./TargetOption/TargetCommonOption/" + tag)
        if node is not None:
            node.text = str(out) + "\\"
    target.find("./TargetOption/TargetCommonOption/OutputName").text = "project_h7_can_pacing"
    for node in project.iter("ScatterFile"):
        if node.text:
            node.text = str((MDK / node.text).resolve())
    project.write(out / "project_h7_can_pacing.uvprojx", encoding="utf-8", xml_declaration=True)
    shutil.copy2(MDK / "project_h7.uvoptx", out / "project_h7_can_pacing.uvoptx")
    if (MDK / "RTE").is_dir():
        shutil.copytree(MDK / "RTE", out / "RTE")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash

    manifest = {
        "purpose": "Static CAN pacing comparison; no automatic Bus-Off recovery",
        "slot_ms": 1, "nominal_per_motor_hz": 250,
        "production_source_sha256": original_hash,
        "baseline_warnings": baseline_output.count("warning:"),
        "diagnostic_warnings": diagnostic_output.count("warning:"),
        "output": str(out),
        "validation": "ARMCC compile and ARMLINK only; hardware test pending",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(link_output.strip())


if __name__ == "__main__":
    main()
