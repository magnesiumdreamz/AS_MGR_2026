#!/usr/bin/env python3
"""Run reproducible de novo motif enrichment with matched background regions.

This is a thin, auditable wrapper around HOMER ``findMotifsGenome.pl``.  It
does not conceal the external dependency or copy its outputs into a new custom
format.  Required YAML fields: foreground_bed, background_bed, genome,
output_directory.  Defaults are size=given, lengths=[6,8,10,12], threads=6,
mask=true, and executable=findMotifsGenome.pl.  Use ``--dry-run`` to print the
fully resolved command without requiring HOMER.

The output manifest records the BED hashes, genome argument, executable, and
parameters.  HOMER's knownResults and homerResults tables remain the primary
enrichment outputs and can be rendered with a general table/forest plotting
tool after inspection.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .common import config_parser, load_yaml, print_plan, require_keys, write_manifest


def command_for(config: dict[str, Any]) -> list[str]:
    command=[str(config.get("executable","findMotifsGenome.pl")),str(config["foreground_bed"]),
             str(config["genome"]),str(config["output_directory"]),"-bg",str(config["background_bed"]),
             "-size",str(config.get("size","given")),"-len",",".join(map(str,config.get("lengths",[6,8,10,12]))),
             "-p",str(config.get("threads",6))]
    if bool(config.get("mask",True)): command.append("-mask")
    command.extend(map(str,config.get("extra_arguments",[])))
    return command


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["foreground_bed","background_bed","genome","output_directory"],"configuration")
    output=Path(config["output_directory"]); output.mkdir(parents=True,exist_ok=True)
    command=command_for(config)
    completed=subprocess.run(command,text=True,capture_output=True)
    log=output/"as_mgr_homer.log"; log.write_text("COMMAND\n"+json.dumps(command)+"\n\nSTDOUT\n"+completed.stdout+"\nSTDERR\n"+completed.stderr,encoding="utf-8")
    if completed.returncode: raise RuntimeError(f"HOMER failed; see {log}")
    manifest=output/"as_mgr_homer.manifest.json"
    write_manifest(manifest,command_name="as-run-motif-enrichment",config=config,
                   inputs=[config["foreground_bed"],config["background_bed"]],outputs=[log,output])
    return [output,log,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    require_keys(config,["foreground_bed","background_bed","genome","output_directory"],"configuration")
    if args.dry_run:
        print_plan("as-run-motif-enrichment",{**config,"resolved_command":command_for(config)}); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
